# Tracks

![Tab. III: Teskoto arc](../../docs/plates/tab-3-teskoto-arc.jpg)
![Tab. IV: Lesnoto Under](../../docs/plates/tab-4-lesnoto-under.jpg)
![Tab. V: Three masters trading](../../docs/plates/tab-5-three-masters.jpg)

Four one-minute pieces played on these drums: tapan, massive tapan, tarabuka and dajre, human variation at 1.
Every piece here was written as a score by an agent.

| piece | what it is | mp3 |
|---|---|---|
| `teskoto_arc` | a free opening, 7/8, a break with one late massive stroke, 9/8 (2+2+2+3), back to 7/8 getting faster, a unison ending | 59 s, -17.6 LUFS |
| `lesnoto_under` | dark and low: the tapans turn in 7 while the hand drums turn in 9, the massive tapan is the sub (its note is 22 Hz), a cut at 26 s, a lock at 45 s | 62 s, -15.0 LUFS |
| `three_masters` | a showcase: a free call, 9/8, the three players trading turns that get shorter, fast 7/16, a choke, a cadence played three times | 56 s, -13.1 LUFS |
| `omen` | slow and heavy, led by the two tapans on the natural voice, in the hall: a heartbeat of dead strokes, a 7/8 procession with a two-second bar that gains weight, three thunder figures on the massive tapan that close in and harden, a last stroke left to ring | 67 s, -18.6 LUFS |

The four mp3s are this package's own renders of the scores beside them, on the natural tapan in the hall (see "A
natural tapan in a hall" in AGENTS.md for what those scores set).

The `.json` next to each mp3 is the playing as a score for this package: every stroke with its time, speed and spot.
All four pass `surdum-drums check`. Each score carries the `mix` keys of its mp3: the `levels` of the drums against
each other, and the tape and limiter settings of its master (see "Mixing" in AGENTS.md).

    uv run surdum-drums render examples/tracks/teskoto_arc.json -o out/teskoto_arc.wav --stems out/teskoto_stems --mp3 --jobs 2

Keep the `-o`: without it the wav goes next to the score, and `--mp3` then writes over the mp3 that is kept here.

A one-minute piece is a long render (see "Speed" in AGENTS.md), and the two tapans take most of it. With `--jobs 2`,
as above, none of the four pieces needs more than 3.0 GB of memory. Do not commit wav files or stems.
