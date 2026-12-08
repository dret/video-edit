"""Planner tests on synthetic speech masks. Run: python3 -m unittest test_planner -v"""
import unittest

import numpy as np

import riverside_cut as rc

DUR = 60.0
N = int(DUR * 6 / rc.HOP)    # masks are long enough for the 360 s boundary test


def mask(*spans):
    m = np.zeros(N, bool)
    for a, b in spans:
        m[int(a / rc.HOP):int(b / rc.HOP)] = True
    return m


def plan(host, guest, **kw):
    p = rc.Params(**kw)
    return [(round(s.start, 1), s.shot) for s in rc.plan_shots(mask(*host), mask(*guest), DUR, p)]


class Planner(unittest.TestCase):
    def test_simple_handoffs(self):
        got = plan([(1, 8), (20, 28)], [(9, 19), (29, 40)])
        self.assertEqual([s for _, s in got], ["combined", "guest", "combined", "guest"])
        self.assertAlmostEqual(got[1][0], 8.8, places=1)    # lead before guest onset
        self.assertAlmostEqual(got[2][0], 19.8, places=1)

    def test_pause_holds_shot(self):
        # guest pauses for 4 s mid-answer: no cut
        got = plan([(1, 8)], [(9, 14), (18, 25)])
        self.assertEqual([s for _, s in got], ["combined", "guest"])

    def test_guest_backchannel_ignored(self):
        # "yeah" over the host's sentence
        got = plan([(1, 20)], [(7, 7.5), (12, 12.4)])
        self.assertEqual([s for _, s in got], ["combined"])

    def test_guest_backchannel_in_host_pause_ignored(self):
        got = plan([(1, 8), (9.2, 20)], [(8.2, 8.9)])
        self.assertEqual([s for _, s in got], ["combined"])

    def test_host_backchannel_ignored(self):
        got = plan([(1, 5), (14, 14.4)], [(6, 25)])
        self.assertEqual([s for _, s in got], ["combined", "guest"])

    def test_short_answer_after_question(self):
        got = plan([(1, 6)], [(7, 7.9)], min_shot=0.5)
        self.assertEqual([s for _, s in got], ["combined", "guest"])

    def test_guest_talks_over_then_takes_floor(self):
        # guest starts at 10 while host talks until 13; guest continues to 25
        got = plan([(1, 13)], [(10, 25)])
        self.assertEqual([s for _, s in got], ["combined", "guest"])
        self.assertAlmostEqual(got[1][0], 13.0, places=1)     # when host stops, not at overlap start

    def test_sustained_overlap_goes_combined(self):
        # host jumps in for 3 s on top of a long guest answer, guest keeps going
        got = plan([(1, 4)], [(5, 30)])
        self.assertEqual([s for _, s in got], ["combined", "guest"])
        got = plan([(1, 4), (15, 18)], [(5, 30)])
        self.assertEqual([s for _, s in got], ["combined", "guest", "combined", "guest"])

    def test_min_shot_removes_flicker(self):
        # a 0.7 s guest answer between two long host turns: a ~2 s guest shot
        args = ([(1, 5), (8.5, 20)], [(6.5, 7.2)])
        self.assertEqual([s for _, s in plan(*args, min_shot=1.5)], ["combined", "guest", "combined"])
        self.assertEqual([s for _, s in plan(*args, min_shot=3.0)], ["combined"])

    def test_overrides(self):
        shots = rc.plan_shots(mask((1, 8)), mask((9, 30)), DUR, rc.Params())
        shots = rc.apply_overrides(shots, [(12, 15, "combined")])
        self.assertEqual([s.shot for s in shots], ["combined", "guest", "combined", "guest"])

    def test_keep_ranges_and_segments(self):
        keep = rc.keep_ranges(60.0, 2.0, 50.0, [(10.0, 12.5), (30, 31)], 24)
        self.assertEqual(len(keep), 3)
        shots = [rc.Shot(0, 20, "combined"), rc.Shot(20, 60, "guest")]
        segs = rc.build_segments(shots, keep, 24)
        self.assertAlmostEqual(segs[-1]["out1"], (50 - 2) - 2.5 - 1, places=1)
        rows = rc.cut_rows(segs, 24)
        self.assertEqual([r["kind"] for r in rows], ["start", "removal", "cut", "removal"])

    def test_detect_bounds(self):
        # short chatter, then host intro (20 s), long answers, closing, then short chatter
        host = [(1, 3), (6, 8), (30, 52), (100, 115), (290, 312), (316, 317)]
        guest = [(4, 5.5), (55, 98), (118, 285), (313, 315), (318, 322)]
        start, end, notes = rc.detect_bounds(mask(*host), mask(*guest), DUR * 6, rc.Params())
        self.assertAlmostEqual(start, 29.0, places=0)
        self.assertAlmostEqual(end, 314.0, places=0)

    def test_detect_bounds_nothing_to_trim(self):
        start, end, _ = rc.detect_bounds(mask((1, 30)), mask((31, 59)), DUR, rc.Params())
        self.assertIsNone(start)
        self.assertIsNone(end)

    def test_bleed_suppression(self):
        n = 1000
        dh = np.full(n, -70.0)
        dg = np.full(n, -70.0)
        dh[100:300] = 0.0      # host speaks; the guest mic hears him 50 dB down
        dg[100:300] = -50.0
        dg[500:700] = 0.0      # guest speaks; the host mic hears her 45 dB down
        dh[500:700] = -45.0
        dh[800:900] = 0.0      # real overlap
        dg[800:900] = 0.0
        p = rc.Params(vad_margin_db=10)
        mh, _ = rc.vad(dh, p)
        mg, _ = rc.vad(dg, p)
        self.assertTrue(mg[150:250].any() and mh[550:650].any())      # both leak without suppression
        mh, mg = rc.suppress_bleed(mh, mg, rc.smooth(dh), rc.smooth(dg), 20.0)
        self.assertTrue(mh[150:250].all() and not mg[150:250].any())
        self.assertTrue(mg[550:650].all() and not mh[550:650].any())
        self.assertTrue(mh[820:880].all() and mg[820:880].all())      # overlap survives

    def test_vad_and_sync(self):
        rng = np.random.default_rng(0)
        t = np.arange(rc.SR * 30) / rc.SR
        sig = (np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)).astype(np.float32) * 0.3
        sig += rng.normal(0, 0.001, len(sig)).astype(np.float32)
        db = rc.band_db(sig)
        m, st = rc.vad(db, rc.Params())
        self.assertTrue(0.4 < m.mean() < 0.6)
        speech = rng.normal(0, 0.1, rc.SR * 50).astype(np.float32)
        lagged = np.concatenate([np.zeros(int(0.35 * rc.SR), np.float32), speech])[:len(speech)]
        lag, psr = rc.gcc_lag(speech, lagged, 5.0, 20.0, 2.0)
        self.assertAlmostEqual(lag, 0.35, places=3)
        self.assertGreater(psr, 7)


if __name__ == "__main__":
    unittest.main()
