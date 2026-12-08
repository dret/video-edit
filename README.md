# riverside-cut

Automates the camera cuts for a Riverside interview. It takes the host recording, the guest recording and the combined view, and renders an MP4 that shows the combined view while you speak and the guest fullscreen while the guest speaks, over one continuous audio track. It also writes a timestamped list of every cut so you can review the result and fix exceptions instead of placing each cut by hand.

Python 3.9+, numpy and ffmpeg/ffprobe on PATH. Nothing else to install, no network access.

## Files to provide

Three files from one Riverside session, from the same recording, unedited:

- your individual recording (`erik.mp4`)
- the guest's individual recording (`alex.mp4`)
- the combined view (`combined.mp4`)

For the first real comparison against an iMovie edit, pick a published episode and also keep the published MP4 (or the iMovie export) next to the three originals. The comparison itself is not built yet; it needs those four files.

## Workflow

```
cd ~/Desktop/github/video-edit
E=~/Desktop/videos/active/alex-bouchard

# 1. sync check and cut list, no rendering (about 15 s the first time, instant after)
python3 riverside_cut.py plan --host $E/erik.mp4 --guest $E/alex.mp4 --combined $E/combined.mp4 --name alex

# 2. render the 90 s stretch with the most handoffs and check pacing and lip sync
python3 riverside_cut.py render --host ... --guest ... --combined ... --name alex --excerpt busiest:90

# 3. or a stretch you choose (source time, mm:ss or hh:mm:ss)
python3 riverside_cut.py render ... --excerpt 21:35+60

# 4. whole episode
python3 riverside_cut.py render ... --name alex
```

Results land next to the source recordings: `<name>_cuts.txt` and `<name>_cuts.csv` (every shot with source time, edited time, shot, duration, reason) and the MP4. Caches and `sync.json` stay in `out/<name>/` (git-ignored). Analysis is cached in `out/<name>/work/`, so re-running `plan` or `render` after changing a threshold takes a second, not a minute.

`render` always prints the sync report and the cuts that fall inside an excerpt. An excerpt is rendered at crf 23, a full episode at crf 20, both 1080p at the source frame rate. `--height 2160` renders 4K. Camera cuts are cross dissolves of 0.5 s centred on the cut time in `cuts.txt` (`--transition 0.8` for longer, `--transition 0` for hard cuts, `--transition-style fadeblack` or any other ffmpeg `xfade` style). Audio is never dissolved. A cut next to a removed range stays a hard cut, so no removed footage shows during a dissolve. `--audio mix` sums the two individual tracks instead of using Riverside's combined audio.

## What it does

Sync: it compares duration and stream start times, then correlates each individual track against the combined audio in 40 s windows near the beginning, the middle and the end, where that person is speaking most. It reports the lag per window with a confidence value. A constant lag (for example +16 ms on one of your episodes) is compensated when frames are picked; a lag that changes across the recording, or a window with no reliable match, is reported as a warning and nothing is silently assumed.

Speech detection: band-limited (150-3800 Hz) frame energy per track against that track's own noise floor, with hysteresis. Because each microphone also hears the other speaker, a track's speech is dropped where the other track is more than `bleed_db` louder relative to its own level.

Camera rules:

- The shot only changes on positive evidence, never on silence, so pauses hold the current shot.
- A host utterance of at least `host_min_turn` seconds goes to the combined view, including when it overlaps the guest.
- A guest utterance goes fullscreen when at least `guest_min_turn` seconds of it are not talked over by the host. When the guest starts over you and keeps going, the cut lands where you stop.
- Shorter guest utterances ("yeah", "mm-hmm") are ignored when host speech sits within `interject_gap` seconds on both sides or overlaps them; an isolated short reply of at least `answer_min` seconds counts as an answer.
- Cuts land `lead` seconds before the speech onset. Shots shorter than `min_shot` are absorbed into their neighbour.

All thresholds are command-line options (`--guest-min-turn 2.0`) or entries under `params` in the episode config. `python3 riverside_cut.py plan --help` lists them with units. To tune pacing: render an excerpt, watch it, change one value, run `plan`, read `cuts.txt`.

## Trims, cut ranges, overrides

A small per-episode JSON file, see `episode.example.json`. Relative paths resolve against the config file. Times are seconds or mm:ss.

- `start`, `end`: keep only this part of the recording.
- `cuts`: ranges to remove. Picture and audio are cut together; cut list rows of kind `removal` show what was removed.
- `overrides`: force a shot for a range (`combined` or `guest`) when the automatic call is wrong.

`--start`, `--end` and `--cut A-B` do the same on the command line.

Interview boundaries: unless `start`/`end` are given (config or command line), the tool guesses them. Banter is back-and-forth in short turns, the interview has long turns, so the start is shortly before the host's first turn of at least 15 s and the end shortly after the last such turn of either speaker (`bound_turn_min`, `bound_pad_start`, `bound_pad_end`). The guess is listed at the top of `<name>_cuts.txt`; a recording that starts and ends on the interview gets nothing trimmed. `--no-auto-trim` turns the guessing off.

Banter: when `start` or `end` trims the recording, whether given or guessed, full renders append the trimmed-off head and tail to the end of the video, head first, in the combined view with its own audio and hard cuts (no dissolves). That keeps the pre-interview and post-interview talk in one file to cut down by hand. The cut list marks those rows `banter`. `--no-banter` (or `"banter": false` in the config) leaves them out. Excerpts never include banter. If the Bensound outro is used, it comes last, after the banter.

All times, including excerpt times and the `source` column of the cut list, are on the combined recording's timeline. The `output` column is the edited timeline after trims.

## Outro

```
python3 riverside_cut.py outro --art thumbnail.png --footage clip.mp4 --music bensound-energy.mp3 \
    --output outro.mp4 --duration 12 --fade 3
python3 riverside_cut.py render ... --outro outro.mp4      # or "outro_file" in the config
```

Footage is shown muted and dimmed as the background, the artwork fades in over it at 70% of the frame height, music fades in over 0.6 s and out together with the picture over the last `--fade` seconds. Options: `--footage-start`, `--music-start`, `--art-height`, `--dim`, `--blur`, `--size`, `--fps`. The outro is appended to full renders only, not to excerpts.

## Tests

`python3 -m unittest test_planner` covers the cut rules, trims and the sync estimator on synthetic signals.

## Known limits

- Speech detection is energy-based. Loud non-speech on one track (a cough, a chair) shorter than `min_speech` is filtered, longer ones are not. A learned detector (Silero, webrtcvad) was not available offline and is not wired in.
- Only two shot types: combined and guest fullscreen. No host fullscreen, no titles.
- Frames are picked at the source frame rate; sources with variable frame rate or different rates per file are not handled.
- A lag that drifts across the recording is reported, not corrected.
