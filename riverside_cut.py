#!/usr/bin/env python3
"""riverside-cut: automate the camera cuts for a Riverside interview.

Inputs: host recording, guest recording, combined view (all from Riverside).
Output: a reviewable MP4 (combined view while the host speaks, guest fullscreen
while the guest speaks, one continuous audio track) plus a timestamped cut list.

Subcommands: sync, plan, render, outro.   See README.md.
Requires: Python 3.9+, numpy, ffmpeg/ffprobe on PATH.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

SR = 16000     # analysis sample rate
HOP = 0.02     # VAD frame length in seconds
COMBINED, GUEST = "combined", "guest"
ALGO = 2       # bump when cached analysis changes meaning


# --------------------------------------------------------------------------- util

def parse_t(v) -> float:
    """Seconds as number, or 'mm:ss', 'hh:mm:ss', 'hh:mm:ss.mmm'."""
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return float(s)
    parts = s.split(":")
    if 2 <= len(parts) <= 3:
        t = 0.0
        for p in parts:
            t = t * 60 + float(p)
        return t
    raise ValueError(f"bad time value: {v!r}")


def fmt_t(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def run(cmd, binary=True):
    r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        raise SystemExit("command failed: %s\n%s" % (" ".join(str(c) for c in cmd),
                                                     r.stderr.decode(errors="replace")[-2500:]))
    return r.stdout


def need_tools():
    for t in ("ffmpeg", "ffprobe"):
        if not shutil.which(t):
            raise SystemExit(f"{t} not found on PATH")


def probe(path) -> dict:
    j = json.loads(run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_streams", "-show_format", path]))
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    num, den = v["avg_frame_rate"].split("/")
    fdur = float(j["format"]["duration"])
    return dict(
        duration=fdur, width=int(v["width"]), height=int(v["height"]),
        fps=float(num) / float(den),
        v_start=float(v.get("start_time", 0) or 0), a_start=float((a or {}).get("start_time", 0) or 0),
        v_dur=float(v.get("duration", fdur) or fdur), a_dur=float((a or {}).get("duration", fdur) or fdur),
        has_audio=a is not None,
    )


# --------------------------------------------------------------------------- params

@dataclass
class Params:
    # voice activity detection
    vad_margin_db: float = 14.0   # speech must exceed the track's noise floor by this much
    vad_hyst_db: float = 5.0      # hysteresis: stays "speaking" until this far below the on-threshold
    merge_gap: float = 0.5        # pauses shorter than this stay inside one utterance
    min_speech: float = 0.25      # shorter bursts are noise (clicks, coughs)
    bleed_db: float = 20.0        # drop a track's speech where the other track is this much louder (mic bleed); 0 = off
    # pacing
    host_min_turn: float = 1.2    # host speech at least this long takes the picture back (combined)
    guest_min_turn: float = 1.5   # guest speech (not talked over by host) at least this long goes fullscreen
    answer_min: float = 0.6       # a shorter guest utterance still counts as an answer if the host is silent around it
    interject_gap: float = 1.0    # ...unless host speech sits within this gap on both sides ("mm-hmm" between sentences)
    lead: float = 0.2             # cut this long before a speech onset
    min_shot: float = 1.5         # shots shorter than this are absorbed into their neighbour
    first_shot: str = COMBINED
    # interview boundaries (used only when --start/--end are not given)
    bound_turn_min: float = 15.0  # a "long turn" (intro, answer, closing) is at least this long; banter is short turns
    bound_turn_gap: float = 1.5   # pauses shorter than this stay inside one turn when looking for long turns
    bound_pad_start: float = 1.0  # start the interview this long before the host's first long turn
    bound_pad_end: float = 2.0    # end it this long after the last long turn


PARAM_HELP = {
    "vad_margin_db": "dB above the noise floor that counts as speech",
    "vad_hyst_db": "dB hysteresis below the on-threshold",
    "merge_gap": "s; pauses shorter than this do not end an utterance",
    "min_speech": "s; shorter speech bursts are ignored as noise",
    "bleed_db": "dB; drop a track's speech where the other track is this much louder relative to its own level (mic bleed); 0 disables",
    "host_min_turn": "s; host speech this long switches to the combined view",
    "guest_min_turn": "s; guest speech this long (not overlapped by host) switches to guest fullscreen",
    "answer_min": "s; shortest isolated guest utterance that still counts as an answer",
    "interject_gap": "s; guest bursts with host speech this close on both sides are interjections",
    "lead": "s; cut this long before a speech onset",
    "min_shot": "s; shots shorter than this are merged into the previous shot",
    "first_shot": "shot at t=0: combined or guest",
    "bound_turn_min": "s; length of a long turn when auto-detecting where the interview starts and ends",
    "bound_turn_gap": "s; pauses shorter than this stay inside a turn in the boundary search",
    "bound_pad_start": "s; the auto-detected start lies this long before the host's first long turn",
    "bound_pad_end": "s; the auto-detected end lies this long after the last long turn",
}


# --------------------------------------------------------------------------- audio features / VAD

def load_audio(path, work: Path) -> np.ndarray:
    st = os.stat(path)
    key = hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:10]
    cache = work / f"{Path(path).stem}.{key}.s16"
    if cache.exists():
        pcm = np.fromfile(cache, dtype=np.int16)
    else:
        raw = run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", SR, "-f", "s16le", "-"])
        pcm = np.frombuffer(raw, dtype=np.int16)
        pcm.tofile(cache)
    return pcm.astype(np.float32) / 32768.0


def band_db(x: np.ndarray) -> np.ndarray:
    """Per-frame log energy in the 150-3800 Hz speech band (HOP-second frames)."""
    n = int(SR * HOP)
    nf = len(x) // n
    win = np.hanning(n).astype(np.float32)
    lo, hi = int(round(150 / (SR / n))), int(round(3800 / (SR / n)))
    out = np.empty(nf, np.float32)
    step = 8192
    for i in range(0, nf, step):
        j = min(nf, i + step)
        fr = x[i * n:j * n].reshape(-1, n) * win
        sp = np.abs(np.fft.rfft(fr, axis=1))[:, lo:hi]
        out[i:j] = 10 * np.log10((sp ** 2).mean(axis=1) + 1e-12)
    return out


def smooth(db: np.ndarray) -> np.ndarray:
    return np.convolve(db, np.ones(3, np.float32) / 3, mode="same")


def suppress_bleed(mh, mg, dh, dg, bleed_db):
    """Each mic also hears the other speaker. Compare the two tracks, each relative to its own loud-speech
    level (90th percentile): where one is far above the other, the quieter track is only picking up bleed."""
    if bleed_db <= 0:
        return mh, mg
    dom = (dh - np.percentile(dh, 90)) - (dg - np.percentile(dg, 90))
    return mh & ~(dom < -bleed_db), mg & ~(dom > bleed_db)


def vad(db: np.ndarray, p: Params):
    d = smooth(db)
    floor = float(np.percentile(d, 10))
    on = floor + p.vad_margin_db
    off = on - p.vad_hyst_db
    mask = np.zeros(len(d), bool)
    active = False
    for i, v in enumerate(d):
        active = (v > off) if active else (v > on)
        mask[i] = active
    return mask, dict(floor_db=floor, on_db=on, off_db=off)


def runs(mask: np.ndarray):
    m = np.concatenate(([0], mask.astype(np.int8), [0]))
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def clean(mask: np.ndarray, merge_f: int, min_f: int) -> np.ndarray:
    m = mask.copy()
    for s, e in runs(~mask):
        if s > 0 and e < len(m) and (e - s) <= merge_f:
            m[s:e] = True
    for s, e in runs(m):
        if (e - s) < min_f:
            m[s:e] = False
    return m


def shift(arr: np.ndarray, lag: float, n: int, fill):
    """Re-time an array so out[i] = arr[i + lag/HOP] (file time -> combined time)."""
    k = int(round(lag / HOP))
    out = np.full(n, fill, arr.dtype)
    lo, hi = max(0, k), min(len(arr), n + k)
    if hi > lo:
        out[lo - k:hi - k] = arr[lo:hi]
    return out


# --------------------------------------------------------------------------- sync

def gcc_lag(ref, x, t0, width, maxlag):
    """Lag (s) of x relative to ref: content at ref time t sits at x time t+lag. Returns (lag, psr)."""
    n = int(width * SR)
    a = int(t0 * SR)
    r = ref[a:a + n]
    L = int(maxlag * SR)
    lo = a - L
    s = np.zeros(n + 2 * L, np.float32)
    seg = x[max(lo, 0):lo + n + 2 * L]
    off = max(0, -lo)
    s[off:off + len(seg)] = seg
    if len(r) < 4 * SR:
        return 0.0, 0.0
    N = 1 << int(np.ceil(np.log2(len(s) + len(r))))
    G = np.fft.rfft(s, N) * np.conj(np.fft.rfft(r, N))
    G = G / (np.abs(G) ** 0.8 + 1e-6)                       # partial phase transform
    f = np.fft.rfftfreq(N, 1 / SR)
    G[(f < 100) | (f > 4000)] = 0
    c = np.abs(np.fft.irfft(G, N)[:2 * L + 1])
    k = int(np.argmax(c))
    peak = c[k]
    side = c.copy()
    side[max(0, k - 80):k + 81] = np.nan
    mu, sd = np.nanmean(side), np.nanstd(side)
    return (k - L) / SR, float((peak - mu) / (sd + 1e-12))


def pick_probes(mask: np.ndarray, duration: float, width: float, region: float = 150.0):
    """Window starts near the beginning, middle and end where this track is busiest."""
    cs = np.concatenate(([0], np.cumsum(mask.astype(np.int64))))
    w = int(width / HOP)

    def best(lo, hi):
        lo_f, hi_f = int(lo / HOP), int((hi - width) / HOP)
        if hi_f <= lo_f:
            return max(0.0, lo)
        idx = np.arange(lo_f, hi_f, int(1 / HOP))
        act = cs[np.minimum(idx + w, len(mask))] - cs[idx]
        return float(idx[int(np.argmax(act))] * HOP)

    mid = duration / 2
    return [best(0, min(region, duration)),
            best(max(0, mid - region / 2), min(duration, mid + region / 2)),
            best(max(0, duration - region), duration)]


def sync_track(name, ref, x, mask, duration, maxlag, width, psr_min, drift_tol):
    probes = []
    for t0 in pick_probes(mask, duration, width):
        lag, psr = gcc_lag(ref, x, t0, width, maxlag)
        probes.append(dict(t=round(t0, 2), lag=round(lag, 4), psr=round(psr, 1), ok=psr >= psr_min))
    good = [p["lag"] for p in probes if p["ok"]]
    res = dict(track=name, probes=probes, warnings=[])
    if not good:
        res.update(lag=0.0, verified=False)
        res["warnings"].append(f"{name}: no reliable audio match against the combined track; assuming lag 0")
    else:
        res.update(lag=float(np.median(good)), verified=True)
        if max(good) - min(good) > drift_tol:
            res["warnings"].append(f"{name}: lag varies by {1000 * (max(good) - min(good)):.0f} ms across the "
                                   f"recording (drift or edits); lag at start/end differ")
        if len(good) < len(probes):
            res["warnings"].append(f"{name}: {len(probes) - len(good)} of {len(probes)} probe windows were unreliable")
    return res


# --------------------------------------------------------------------------- planner

@dataclass
class Shot:
    start: float
    end: float
    shot: str
    reason: str = ""


def plan_shots(host_mask, guest_mask, duration, p: Params):
    mf = lambda s: max(1, int(round(s / HOP)))
    H = clean(host_mask, mf(p.merge_gap), mf(p.min_speech))
    G = clean(guest_mask, mf(p.merge_gap), mf(p.min_speech))
    h_turns = [(a, b) for a, b in runs(H) if (b - a) * HOP >= p.host_min_turn]
    HT = np.zeros(len(H), bool)
    for a, b in h_turns:
        HT[a:b] = True
    h_starts = [a for a, _ in h_turns]
    h_ends = [b for _, b in h_turns]
    gap_f = int(round(p.interject_gap / HOP))

    events = [(max(0.0, a * HOP - p.lead), COMBINED, "host turn") for a, b in h_turns]
    for a, b in runs(G):
        stretches = [(a + s, a + e) for s, e in runs(~HT[a:b]) if (e - s) * HOP >= p.guest_min_turn]
        if stretches:
            for s0, _ in stretches:
                events.append((s0 * HOP - (p.lead if s0 == a else 0.0), GUEST, "guest turn"))
            continue
        if (b - a) * HOP >= p.answer_min and not HT[a:b].any():
            before = any(0 <= a - e <= gap_f for e in h_ends)
            after = any(0 <= s - b <= gap_f for s in h_starts)
            if not (before and after):
                events.append((a * HOP - p.lead, GUEST, "guest answer"))
    events.sort(key=lambda e: e[0])

    shots = [Shot(0.0, duration, p.first_shot, "start")]
    for t, s, why in events:
        t = max(0.0, min(t, duration))
        if s == shots[-1].shot:
            continue
        if t <= shots[-1].start:            # event at/before the current shot's start: replace it
            shots[-1].shot, shots[-1].reason = s, why
            continue
        shots[-1].end = t
        shots.append(Shot(t, duration, s, why))
    return merge_same(enforce_min_shot(shots, p.min_shot))


def detect_bounds(mh, mg, duration, p: Params):
    """Guess where the interview proper starts and ends.

    Banter is back-and-forth in short turns; the interview has long turns (the host's intro, the answers,
    the closing). Start: shortly before the host's first long turn. End: shortly after the last long turn of
    either speaker. Anything outside is kept as banter, so a wrong guess costs a manual re-trim, not content.
    Returns (start, end, notes); a bound is None when there is nothing to trim or the guess is implausible.
    """
    mf = lambda s: max(1, int(round(s / HOP)))
    long_turns = lambda m: [(a * HOP, b * HOP) for a, b in runs(clean(m, mf(p.bound_turn_gap), mf(p.min_speech)))
                            if (b - a) * HOP >= p.bound_turn_min]
    ht, gt = long_turns(mh), long_turns(mg)
    notes = []
    start = end = None
    if ht:
        start = max(0.0, ht[0][0] - p.bound_pad_start)
        notes.append(f"start {fmt_t(start)}: host's first long turn begins at {fmt_t(ht[0][0])}")
    allt = sorted(ht + gt)
    if allt:
        end = min(duration, allt[-1][1] + p.bound_pad_end)
        notes.append(f"end {fmt_t(end)}: last long turn ends at {fmt_t(allt[-1][1])}")
    if start is not None and start < 3.0:
        start = None
        notes[0] += " (under 3 s from the start: nothing to trim)"
    if end is not None and duration - end < 3.0:
        end = None
        notes[-1] += " (under 3 s from the end: nothing to trim)"
    if start is not None and start > 0.25 * duration:
        notes.append(f"ignored start: {fmt_t(start)} is more than a quarter into the recording")
        start = None
    if end is not None and end < 0.75 * duration:
        notes.append(f"ignored end: {fmt_t(end)} is less than three quarters into the recording")
        end = None
    return start, end, notes


def merge_same(shots):
    out = []
    for s in shots:
        if out and out[-1].shot == s.shot:
            out[-1].end = s.end
        else:
            out.append(Shot(s.start, s.end, s.shot, s.reason))
    return out


def enforce_min_shot(shots, min_shot):
    shots = merge_same(shots)
    while len(shots) > 1:
        short = [(s.end - s.start, i) for i, s in enumerate(shots) if s.end - s.start < min_shot]
        if not short:
            break
        _, i = min(short)
        if i > 0:
            shots[i - 1].end = shots[i].end
        else:
            shots[1].start = shots[0].start
        del shots[i]
        shots = merge_same(shots)
    return shots


def apply_overrides(shots, overrides):
    for a, b, label in overrides:
        out = []
        for s in shots:
            if s.end <= a or s.start >= b:
                out.append(s)
                continue
            if s.start < a:
                out.append(Shot(s.start, a, s.shot, s.reason))
            out.append(Shot(max(s.start, a), min(s.end, b), label, "override"))
            if s.end > b:
                out.append(Shot(b, s.end, s.shot, s.reason))
        shots = merge_same(out)
    return shots


def snap(t, fps):
    return round(t * fps) / fps


def keep_ranges(duration, start, end, cuts, fps):
    ranges = [(snap(start or 0.0, fps), snap(min(end, duration) if end else duration, fps))]
    for c0, c1 in sorted((snap(a, fps), snap(b, fps)) for a, b in cuts):
        new = []
        for x, y in ranges:
            if c1 <= x or c0 >= y:
                new.append((x, y))
                continue
            if c0 > x:
                new.append((x, c0))
            if c1 < y:
                new.append((c1, y))
        ranges = new
    return [(x, y) for x, y in ranges if y - x > 0.5 / fps]


def build_segments(shots, ranges, fps, window=None):
    """Intersect shots with kept ranges (and an optional excerpt window), all in source time."""
    if window:
        ranges = [(max(x, window[0]), min(y, window[1])) for x, y in ranges]
        ranges = [(x, y) for x, y in ranges if y - x > 0.5 / fps]
    segs = []
    for x, y in ranges:
        for s in shots:
            a, b = max(x, snap(s.start, fps)), min(y, snap(s.end, fps))
            if b - a > 0.5 / fps:
                segs.append(dict(src0=a, src1=b, shot=s.shot, reason=s.reason))
    out = []
    for g in segs:     # merge contiguous same-shot pieces
        if out and out[-1]["shot"] == g["shot"] and abs(out[-1]["src1"] - g["src0"]) < 0.5 / fps:
            out[-1]["src1"] = g["src1"]
        else:
            out.append(g)
    return assign_out(out)


def assign_out(segs):
    t = 0.0
    for g in segs:
        g["out0"] = t
        t += g["src1"] - g["src0"]
        g["out1"] = t
    return segs


def banter_segments(c):
    """Head (before --start) and tail (after --end) of the recording, combined view, appended raw for manual trimming."""
    fps, out = c.fps, []
    if c.start and c.start > 1.0:
        out.append(dict(src0=0.0, src1=snap(c.start, fps), shot=COMBINED, hard=True,
                        reason="banter from before the interview (raw, for manual trimming)"))
    last = int(c.duration * fps) / fps
    if c.end and last - c.end > 1.0:
        out.append(dict(src0=snap(c.end, fps), src1=last, shot=COMBINED, hard=True,
                        reason="banter from after the interview (raw, for manual trimming)"))
    return out


def cut_rows(segs, fps):
    rows = []
    for i, g in enumerate(segs):
        if i == 0:
            kind, note = "start", g["reason"]
        elif g.get("hard"):
            kind, note = "banter", g["reason"]
        elif abs(segs[i - 1]["src1"] - g["src0"]) > 0.5 / fps:
            kind = "removal"
            note = f"removed {fmt_t(segs[i - 1]['src1'])} - {fmt_t(g['src0'])} ({g['src0'] - segs[i - 1]['src1']:.2f}s)"
            if segs[i - 1]["shot"] != g["shot"]:
                note += f"; then {g['reason']}"
        else:
            kind, note = "cut", g["reason"]
        rows.append(dict(n=i + 1, kind=kind, source_s=round(g["src0"], 3), source_tc=fmt_t(g["src0"]),
                         output_s=round(g["out0"], 3), output_tc=fmt_t(g["out0"]), shot=g["shot"],
                         duration_s=round(g["src1"] - g["src0"], 3), note=note))
    return rows


def write_cuts(rows, outdir: Path, title, prefix="", notes=()):
    with open(outdir / f"{prefix}cuts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# {title}", f"# {len(rows)} shots; source = combined-recording timeline, output = edited timeline",
             *[f"# {n}" for n in notes], "",
             f"{'#':>4}  {'source':<12}  {'output':<12}  {'shot':<9} {'dur':>7}  kind     note"]
    for r in rows:
        lines.append(f"{r['n']:>4}  {r['source_tc']:<12}  {r['output_tc']:<12}  {r['shot']:<9} "
                     f"{r['duration_s']:>7.2f}  {r['kind']:<8} {r['note']}")
    (outdir / f"{prefix}cuts.txt").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- context (inputs, config, cache)

def load_config(path):
    if not path:
        return {}, Path.cwd()
    p = Path(path).resolve()
    return json.loads(p.read_text()), p.parent


def add_common(ap):
    ap.add_argument("--host", help="your individual Riverside recording")
    ap.add_argument("--guest", help="the guest's individual recording")
    ap.add_argument("--combined", help="Riverside's combined (gallery) recording")
    ap.add_argument("--config", help="per-episode JSON config (inputs, trims, cuts, overrides, params)")
    ap.add_argument("--out", help="output directory (default: out/<name>)")
    ap.add_argument("--name", help="episode name (default: folder of the combined file)")
    ap.add_argument("--start", help="trim: start of the episode (mm:ss or seconds)")
    ap.add_argument("--end", help="trim: end of the episode")
    ap.add_argument("--cut", action="append", default=[], metavar="A-B",
                    help="remove this range, e.g. 10:05-10:40 (repeatable)")
    ap.add_argument("--no-banter", action="store_true",
                    help="do not append the raw material before --start and after --end to the end of full renders")
    ap.add_argument("--no-auto-trim", action="store_true",
                    help="do not guess where the interview starts and ends; trim only with --start/--end")
    ap.add_argument("--max-offset", type=float, default=3.0, help="largest sync offset to search for, seconds")
    ap.add_argument("--psr-min", type=float, default=7.0, help="minimum correlation confidence for a sync probe")
    ap.add_argument("--no-cache", action="store_true")
    for f in fields(Params):
        ap.add_argument("--" + f.name.replace("_", "-"), dest="p_" + f.name,
                        type=(str if f.type == "str" else float), default=None, help=PARAM_HELP[f.name])


class Ctx:
    pass


def make_ctx(a) -> Ctx:
    need_tools()
    cfg, base = load_config(a.config)
    c = Ctx()
    inp = cfg.get("inputs", {})

    def pth(cli, key):
        v = cli or inp.get(key)
        if not v:
            raise SystemExit(f"missing input: --{key} (or inputs.{key} in the config)")
        p = Path(v)
        p = p if p.is_absolute() or cli else base / p
        if not p.exists():
            raise SystemExit(f"file not found: {p}")
        return str(p)

    c.host, c.guest, c.combined = pth(a.host, "host"), pth(a.guest, "guest"), pth(a.combined, "combined")
    c.name = a.name or cfg.get("name") or Path(c.combined).resolve().parent.name
    c.out = Path(a.out or cfg.get("out") or Path("out") / c.name)
    c.work = c.out / "work"
    c.work.mkdir(parents=True, exist_ok=True)
    pv = {f.name: (cfg.get("params", {}).get(f.name)) for f in fields(Params)}
    for f in fields(Params):
        cli = getattr(a, "p_" + f.name)
        if cli is not None:
            pv[f.name] = cli
    c.params = Params(**{k: v for k, v in pv.items() if v is not None})
    c.start = parse_t(a.start if a.start else cfg["start"]) if (a.start or "start" in cfg) else None
    c.end = parse_t(a.end if a.end else cfg["end"]) if (a.end or "end" in cfg) else None
    cuts = [(parse_t(x[0]), parse_t(x[1])) for x in cfg.get("cuts", [])]
    for s in a.cut:
        m = re.fullmatch(r"\s*(.+?)\s*-\s*(.+?)\s*", s)
        if not m:
            raise SystemExit(f"bad --cut {s!r}; use A-B like 10:05-10:40")
        cuts.append((parse_t(m.group(1)), parse_t(m.group(2))))
    c.cuts = cuts
    c.overrides = [(parse_t(o["from"]), parse_t(o["to"]), {"host": COMBINED}.get(o["shot"], o["shot"]))
                   for o in cfg.get("overrides", [])]
    for _, _, lab in c.overrides:
        if lab not in (COMBINED, GUEST):
            raise SystemExit(f"override shot must be 'combined' or 'guest', got {lab!r}")
    c.cfg, c.args, c.base = cfg, a, base
    c.banter = not a.no_banter and cfg.get("banter", True)
    c.auto_trim = not a.no_auto_trim and cfg.get("auto_trim", True)
    return c


def analyze(c: Ctx, quiet=False):
    """Probe, load audio, check sync, compute per-frame speech energy. Cached by file fingerprint."""
    a = c.args
    info = {k: probe(getattr(c, k)) for k in ("host", "guest", "combined")}
    c.info = info
    c.fps = info["combined"]["fps"]
    c.duration = info["combined"]["duration"]
    fp = [[os.path.abspath(getattr(c, k)), os.stat(getattr(c, k)).st_size] for k in ("host", "guest", "combined")]
    fp += [a.max_offset, a.psr_min, ALGO]
    cache = c.work / "analysis.npz"
    if cache.exists() and not a.no_cache:
        z = np.load(cache, allow_pickle=True)
        if json.loads(str(z["fp"])) == fp:
            c.db_h, c.db_g = z["db_h"], z["db_g"]
            c.sync = json.loads(str(z["sync"]))
            return
    if not quiet:
        log("analysing audio (cached for next time)...")
    x_h, x_g, ref = (load_audio(getattr(c, k), c.work) for k in ("host", "guest", "combined"))
    c.db_h, c.db_g = band_db(x_h), band_db(x_g)
    mh, _ = vad(c.db_h, c.params)
    mg, _ = vad(c.db_g, c.params)
    drift_tol = 1.5 / c.fps
    sync = dict(
        host=sync_track("host", ref, x_h, mh, c.duration, a.max_offset, 40.0, a.psr_min, drift_tol),
        guest=sync_track("guest", ref, x_g, mg, c.duration, a.max_offset, 40.0, a.psr_min, drift_tol),
    )
    pk = float(np.max(np.abs(ref)))
    sync["combined_audio"] = dict(peak_dbfs=round(20 * np.log10(pk + 1e-9), 1),
                                  clipped_samples=int(np.sum(np.abs(ref) > 0.999)))
    c.sync = sync
    np.savez(cache, fp=json.dumps(fp), db_h=c.db_h, db_g=c.db_g, sync=json.dumps(sync))


def sync_report(c: Ctx) -> str:
    L = []
    for k in ("host", "guest", "combined"):
        i = c.info[k]
        L.append(f"{k:<9} {i['width']}x{i['height']} @{i['fps']:.3f}fps  duration {i['duration']:.3f}s  "
                 f"(video {i['v_dur']:.3f}s, audio {i['a_dur']:.3f}s)")
    warn = []
    ref = c.info["combined"]["duration"]
    for k in ("host", "guest"):
        d = c.info[k]["duration"] - ref
        if abs(d) > 0.25:
            warn.append(f"{k}: duration differs from combined by {d:+.3f}s")
    for k in ("host", "guest", "combined"):
        i = c.info[k]
        if abs(i["v_start"] - i["a_start"]) > 0.02:
            warn.append(f"{k}: video and audio start {1000 * (i['a_start'] - i['v_start']):+.0f} ms apart inside the file")
        if abs(i["v_dur"] - i["a_dur"]) > 0.25:
            warn.append(f"{k}: video and audio streams differ in length by {i['v_dur'] - i['a_dur']:+.2f}s")
    L.append("")
    L.append("audio alignment against the combined recording (positive lag: the file runs late)")
    for k in ("host", "guest"):
        s = c.sync[k]
        for p in s["probes"]:
            L.append(f"  {k:<6} at {fmt_t(p['t'])}  lag {1000 * p['lag']:+7.1f} ms   confidence {p['psr']:>5.1f}"
                     f"{'' if p['ok'] else '   (unreliable)'}")
        L.append(f"  {k:<6} -> using lag {1000 * s['lag']:+.1f} ms {'(verified)' if s['verified'] else '(UNVERIFIED)'}")
        warn += s["warnings"]
    ca = c.sync["combined_audio"]
    L.append(f"\ncombined audio: peak {ca['peak_dbfs']} dBFS, {ca['clipped_samples']} clipped samples")
    if ca["clipped_samples"] > 50:
        warn.append("combined audio shows clipping; try --audio mix")
    for k in ("host", "guest"):
        if abs(c.sync[k]["lag"]) > 0.5 / c.fps and c.sync[k]["verified"]:
            warn.append(f"{k}: offset of {1000 * c.sync[k]['lag']:.0f} ms (> half a frame) is compensated when picking frames")
    L.append("")
    L += [("WARNING: " + w) for w in warn] or ["sync: no problems found"]
    return "\n".join(L)


def make_plan(c: Ctx):
    n = int(c.duration / HOP)
    dh = shift(c.db_h, c.sync["host"]["lag"], n, -120.0)      # onto the combined timeline
    dg = shift(c.db_g, c.sync["guest"]["lag"], n, -120.0)
    mh, hs = vad(dh, c.params)
    mg, gs = vad(dg, c.params)
    mh, mg = suppress_bleed(mh, mg, smooth(dh), smooth(dg), c.params.bleed_db)
    c.auto_notes = []
    if c.auto_trim and (c.start is None or c.end is None):
        a_start, a_end, c.auto_notes = detect_bounds(mh, mg, c.duration, c.params)
        if c.start is None:
            c.start = a_start
        if c.end is None:
            c.end = a_end
        c.auto_notes = [("auto: " + x) for x in c.auto_notes]
    shots = plan_shots(mh, mg, c.duration, c.params)
    shots = apply_overrides(shots, c.overrides)
    c.vad_stats = dict(host=hs, guest=gs, host_speech_frac=float(mh.mean()), guest_speech_frac=float(mg.mean()))
    c.shots = shots
    c.keep = keep_ranges(c.duration, c.start, c.end, c.cuts, c.fps)
    c.segs = build_segments(shots, c.keep, c.fps)
    if c.banter:
        c.segs = assign_out(c.segs + banter_segments(c))
    c.rows = cut_rows(c.segs, c.fps)
    c.results = Path(c.combined).absolute().parent      # results go next to the source files
    note = []
    if c.start is not None or c.end is not None:
        note.append(f"interview: {fmt_t(c.start or 0)} - {fmt_t(c.end or c.duration)}")
    write_cuts(c.rows, c.results, f"{c.name}: camera cuts", prefix=f"{c.name}_", notes=note + c.auto_notes)


def plan_summary(c: Ctx) -> str:
    v = c.vad_stats
    main = [r for r in c.rows if r["kind"] != "banter"]
    ng = sum(1 for r in main if r["shot"] == GUEST)
    tg = sum(r["duration_s"] for r in main if r["shot"] == GUEST)
    tot = sum(r["duration_s"] for r in main)
    extra = sum(r["duration_s"] for r in c.rows if r["kind"] == "banter")
    return (f"speech: host {100 * v['host_speech_frac']:.0f}% of the time (floor {v['host']['floor_db']:.0f} dB, "
            f"threshold {v['host']['on_db']:.0f} dB); guest {100 * v['guest_speech_frac']:.0f}% "
            f"(floor {v['guest']['floor_db']:.0f} dB, threshold {v['guest']['on_db']:.0f} dB)\n"
            f"{len(main)} shots, {ng} on the guest ({tg:.0f}s of {tot:.0f}s), average shot {tot / len(main):.1f}s"
            + (f"; plus {extra:.0f}s of raw banter appended at the end" if extra else "") + "\n"
            + "".join(f"{n}\n" for n in c.auto_notes) +
            f"wrote {c.results / (c.name + '_cuts.txt')} and {c.results / (c.name + '_cuts.csv')}")


# --------------------------------------------------------------------------- render

def x264(crf, preset):
    return ["-c:v", "libx264", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p"]


def encode_segment(src, seek, nframes, size, fps, crf, preset, dest):
    w, h = size
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}")
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(seek, 0):.4f}", "-i", src, "-an", "-frames:v", nframes,
         "-vf", vf, *x264(crf, preset), "-r", fps, "-video_track_timescale", "24000", dest])


def encode_transition(srcA, seekA, srcB, seekB, nframes, size, fps, crf, preset, style, dest):
    """Dissolve from shot A to shot B over nframes (both clips run in parallel from their own source)."""
    w, h = size
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}")
    d = nframes / fps
    pre = d + 0.25
    run(["ffmpeg", "-y", "-v", "error",
         "-ss", f"{max(seekA, 0):.4f}", "-t", f"{pre:.4f}", "-i", srcA,
         "-ss", f"{max(seekB, 0):.4f}", "-t", f"{pre:.4f}", "-i", srcB,
         "-filter_complex", f"[0:v]{vf}[a];[1:v]{vf}[b];[a][b]xfade=transition={style}:duration={d:.5f}:offset=0,format=yuv420p[v]",
         "-map", "[v]", "-an", "-frames:v", nframes, *x264(crf, preset), "-r", fps,
         "-video_track_timescale", "24000", dest])


def audio_chain(segs, mode, lags, has_outro):
    parts, labels = [], []
    for i, g in enumerate(segs):
        a, b = g["src0"], g["src1"]
        if mode == "combined":
            parts.append(f"[0:a]atrim=start={a:.5f}:end={b:.5f},asetpts=PTS-STARTPTS,aresample=48000,"
                         f"pan=stereo|c0=c0|c1=c0[p{i}]")
        else:
            parts.append(f"[0:a]atrim=start={a + lags['host']:.5f}:end={b + lags['host']:.5f},"
                         f"asetpts=PTS-STARTPTS,aresample=48000[h{i}]")
            parts.append(f"[1:a]atrim=start={a + lags['guest']:.5f}:end={b + lags['guest']:.5f},"
                         f"asetpts=PTS-STARTPTS,aresample=48000[g{i}]")
            parts.append(f"[h{i}][g{i}]amix=inputs=2:duration=longest:normalize=0,"
                         f"pan=stereo|c0=c0|c1=c0[p{i}]")
        labels.append(f"[p{i}]")
    if has_outro:
        idx = 2 if mode == "mix" else 1
        parts.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo[po]")
        labels.append("[po]")
    parts.append("".join(labels) + f"concat=n={len(labels)}:v=0:a=1[a]")
    return ";".join(parts)


def parse_excerpt(spec, c: Ctx):
    """'10:00+60' | 'busiest' | 'busiest:90' -> (start, end) in source time."""
    if spec.startswith("busiest"):
        dur = parse_t(spec.split(":", 1)[1]) if ":" in spec else 90.0
        main = [g for g in c.segs if not g.get("hard")]
        times = [g["src0"] for g in main[1:]]
        lo, hi = main[0]["src0"], main[-1]["src1"]
        best, bt = -1, lo
        for t0 in np.arange(lo, max(lo + 1, hi - dur), 5.0):
            k = sum(1 for t in times if t0 <= t < t0 + dur)
            if k > best:
                best, bt = k, float(t0)
        return bt, min(bt + dur, hi)
    if "+" in spec:
        s, d = spec.split("+", 1)
        s = parse_t(s)
        return s, s + parse_t(d)
    raise SystemExit("--excerpt takes START+DURATION (e.g. 10:00+60) or busiest[:DURATION]")


def cmd_render(a):
    c = make_ctx(a)
    analyze(c)
    print(sync_report(c))
    make_plan(c)
    print(plan_summary(c))
    fps = c.fps
    window, tag = None, "full"
    if a.excerpt:
        window = parse_excerpt(a.excerpt, c)
        window = (snap(window[0], fps), snap(window[1], fps))
        tag = f"excerpt_{fmt_t(window[0])[:8].replace(':', '-')}+{window[1] - window[0]:.0f}s"
    segs = build_segments(c.shots, c.keep, fps, window) if window else c.segs
    if not segs:
        raise SystemExit("nothing to render (excerpt outside the kept range?)")
    h_out = int(a.height)
    w = int(round(h_out * c.info["combined"]["width"] / c.info["combined"]["height"] / 2) * 2)
    outro = a.outro or (str(c.base / c.cfg["outro_file"]) if c.cfg.get("outro_file") else None)
    if outro and window:
        outro = None
    crf = str(a.crf if a.crf is not None else (23 if window else 20))
    preset = a.preset
    lags = dict(host=c.sync["host"]["lag"], guest=c.sync["guest"]["lag"])
    srcfile = {COMBINED: c.combined, GUEST: c.guest}
    out_path = Path(a.output) if a.output else c.results / f"{c.name}_{tag}.mp4"
    tmp = Path(tempfile.mkdtemp(prefix="riverside-cut-"))
    segdir = Path(a.segments_dir) if a.segments_dir else c.work / "segments"
    segdir.mkdir(parents=True, exist_ok=True)
    ok = False
    try:
        nfr = [max(1, int(round((g["src1"] - g["src0"]) * fps))) for g in segs]
        lagof = lambda g: lags["guest"] if g["shot"] == GUEST else 0.0
        h = int(round(a.transition * fps / 2)) if a.transition > 0 else 0
        trans = []          # trans[i]: dissolve between segs[i] and segs[i+1]?
        for i in range(len(segs) - 1):
            contiguous = abs(segs[i]["src1"] - segs[i + 1]["src0"]) < 0.5 / fps and not segs[i + 1].get("hard")
            trans.append(bool(h) and contiguous and nfr[i] > 2 * h and nfr[i + 1] > 2 * h)
        jobs = []
        for i, g in enumerate(segs):
            hl = h if i > 0 and trans[i - 1] else 0
            hr = h if i < len(trans) and trans[i] else 0
            seek = g["src0"] + hl / fps + lagof(g)
            jobs.append((encode_segment, (srcfile[g["shot"]], seek, nfr[i] - hl - hr, (w, h_out), fps, crf, preset,
                                          "a%d" % i)))
            if hr:
                n = segs[i + 1]
                jobs.append((encode_transition, (srcfile[g["shot"]], g["src1"] - h / fps + lagof(g),
                                                 srcfile[n["shot"]], n["src0"] - h / fps + lagof(n), 2 * h,
                                                 (w, h_out), fps, crf, preset, a.transition_style,
                                                 "b%d" % i)))
        if outro:
            oi = probe(outro)
            jobs.append((encode_segment, (outro, 0.0, int(round(oi["duration"] * fps)), (w, h_out), fps, crf, preset,
                                          "outro")))
        log(f"rendering {len(segs)} shots{' + outro' if outro else ''} at {w}x{h_out} ({tag}), "
            f"{'dissolves of %.2fs' % a.transition if h else 'hard cuts'}...")
        # each segment is cached by a hash of what it contains, so an interrupted render resumes
        def seg_path(j):
            key = repr([j[0].__name__, [str(x) for x in j[1][:-1]],
                        [(os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in (j[1][0], j[1][2] if j[0] is encode_transition else j[1][0])]])
            return segdir / (hashlib.md5(key.encode()).hexdigest()[:16] + ".mp4")
        jobs = [(j[0], j[1][:-1] + (seg_path(j),)) for j in jobs]
        todo = [j for j in jobs if not j[1][-1].exists()]
        if len(todo) < len(jobs):
            log(f"  resuming: {len(jobs) - len(todo)} of {len(jobs)} segments already rendered")
        done = [len(jobs) - len(todo)]

        def work(j):
            dest = j[1][-1]
            part = dest.with_name(dest.stem + ".part.mp4")
            j[0](*j[1][:-1], part)
            os.replace(part, dest)
            done[0] += 1
            if done[0] % 10 == 0 or done[0] == len(jobs):
                log(f"  {done[0]}/{len(jobs)} segments")
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            list(ex.map(work, todo))
        listing = tmp / "list.txt"
        listing.write_text("".join(f"file '{j[1][-1]}'\n" for j in jobs))
        # audio: one continuous track
        mode = a.audio
        ins = ["-i", c.combined] if mode == "combined" else ["-i", c.host, "-i", c.guest]
        if outro:
            ins += ["-i", outro]
        audio = tmp / "audio.m4a"
        run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", audio_chain(segs, mode, lags, bool(outro)),
             "-map", "[a]", "-c:a", "aac", "-b:a", "192k", audio])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", listing, "-i", audio,
             "-map", "0:v", "-map", "1:a", "-c", "copy", "-movflags", "+faststart", out_path])
        ok = True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if ok and not a.keep_segments:
            shutil.rmtree(segdir, ignore_errors=True)
    print(f"\nwrote {out_path}")
    if window:
        print(f"excerpt {fmt_t(window[0])} - {fmt_t(window[1])} (source time); cuts in it:")
        for r in c.rows:
            if window[0] <= r["source_s"] < window[1]:
                print(f"  {r['source_tc']}  {r['shot']:<9} {r['note']}")


# --------------------------------------------------------------------------- outro

def cmd_outro(a):
    need_tools()
    for p in (a.art, a.footage, a.music):
        if not Path(p).exists():
            raise SystemExit(f"file not found: {p}")
    w, h = (int(x) for x in a.size.lower().split("x"))
    d, fade, fps = a.duration, a.fade, a.fps
    bg = (f"[1:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},"
          f"eq=brightness={-a.dim}:saturation=0.85" + (f",gblur=sigma={a.blur}" if a.blur > 0 else "") + "[bg]")
    art = (f"[0:v]scale=-2:{int(h * a.art_height) // 2 * 2},format=rgba,"
           f"fade=t=in:st=0.4:d=0.8:alpha=1[art]")
    comp = (f"[bg][art]overlay=(W-w)/2:(H-h)/2:shortest=0,fade=t=out:st={d - fade}:d={fade},"
            f"format=yuv420p,fps={fps}[v]")
    af = (f"[2:a]atrim=0:{d},asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.6,"
          f"afade=t=out:st={d - fade}:d={fade},aresample=48000,aformat=channel_layouts=stereo[a]")
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-loop", "1", "-framerate", fps, "-t", d, "-i", a.art,
           "-stream_loop", "-1", "-ss", a.footage_start, "-t", d, "-i", a.footage,
           "-stream_loop", "-1", "-ss", a.music_start, "-t", d, "-i", a.music,
           "-filter_complex", ";".join([bg, art, comp, af]), "-map", "[v]", "-map", "[a]",
           *x264(str(a.crf), a.preset), "-r", fps, "-video_track_timescale", "24000",
           "-c:a", "aac", "-b:a", "192k", "-t", d, "-movflags", "+faststart", a.output]
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    run(cmd)
    print(f"wrote {a.output}  ({d:.1f}s, music fades out over the last {fade:.1f}s)")


# --------------------------------------------------------------------------- other commands / main

def cmd_sync(a):
    c = make_ctx(a)
    analyze(c)
    print(sync_report(c))
    (c.out / "sync.json").write_text(json.dumps(c.sync, indent=1))


def cmd_plan(a):
    c = make_ctx(a)
    analyze(c)
    print(sync_report(c))
    print()
    make_plan(c)
    print(plan_summary(c))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="riverside_cut", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync", help="check that the three files share a timeline")
    add_common(s)
    s.set_defaults(fn=cmd_sync)
    s = sub.add_parser("plan", help="sync check + camera cut list (no rendering)")
    add_common(s)
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("render", help="render the MP4 (whole episode or an excerpt)")
    add_common(s)
    s.add_argument("--excerpt", help="START+DURATION (10:00+60) or busiest[:DURATION]; source time")
    s.add_argument("--audio", choices=("combined", "mix"), default="combined",
                   help="combined: Riverside's combined audio; mix: sum of both individual tracks")
    s.add_argument("--height", default=1080, help="output height (default 1080)")
    s.add_argument("--crf", type=int, help="x264 quality (default 20, 23 for excerpts)")
    s.add_argument("--preset", default="veryfast")
    s.add_argument("--transition", type=float, default=0.5,
                   help="dissolve length in seconds at each camera cut, centred on the cut; 0 = hard cuts (default 0.5)")
    s.add_argument("--transition-style", default="fade",
                   help="ffmpeg xfade style: fade (cross dissolve), fadeblack, wipeleft, ... (default fade)")
    s.add_argument("--segments-dir", help="where rendered shots are kept until the render finishes "
                   "(default out/<name>/work/segments); re-running resumes an interrupted render")
    s.add_argument("--keep-segments", action="store_true")
    s.add_argument("--jobs", type=int, default=2, help="parallel segment encodes")
    s.add_argument("--outro", help="outro.mp4 from the 'outro' command, appended to full renders")
    s.add_argument("--output", help="output file (default: next to the combined recording)")
    s.set_defaults(fn=cmd_render)
    s = sub.add_parser("outro", help="build the reusable outro: artwork + muted footage + music with fade")
    s.add_argument("--art", required=True, help="episode thumbnail / artwork image")
    s.add_argument("--footage", required=True, help="short footage clip (its audio is dropped)")
    s.add_argument("--music", required=True, help="Bensound (or other) audio file")
    s.add_argument("--output", default="outro.mp4")
    s.add_argument("--duration", type=float, default=12.0)
    s.add_argument("--fade", type=float, default=3.0, help="seconds of music/picture fade at the end")
    s.add_argument("--size", default="1920x1080")
    s.add_argument("--fps", type=float, default=24)
    s.add_argument("--art-height", type=float, default=0.7, help="artwork height as a fraction of the frame")
    s.add_argument("--dim", type=float, default=0.25, help="darken the footage (0-1)")
    s.add_argument("--blur", type=float, default=0.0, help="blur the footage (sigma)")
    s.add_argument("--footage-start", default="0")
    s.add_argument("--music-start", default="0")
    s.add_argument("--crf", type=int, default=20)
    s.add_argument("--preset", default="veryfast")
    s.set_defaults(fn=cmd_outro)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
