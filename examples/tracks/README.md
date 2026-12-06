# Tracks

![Tab. III: Teskoto arc](../../docs/plates/tab-3-teskoto-arc.jpg)
![Tab. IV: Lesnoto Under](../../docs/plates/tab-4-lesnoto-under.jpg)
![Tab. V: Three masters trading](../../docs/plates/tab-5-three-masters.jpg)

Four one-minute pieces played on these drums: tapan, massive tapan, tarabuka and dajre, human variation at 1. Each
was written by an agent as a score and checked in numbers, the way AGENTS.md describes.

| piece | what it is | mp3 |
|---|---|---|
| `teskoto_arc` | a free opening, 7/8, a break with one late massive stroke, 9/8 (2+2+2+3), back to 7/8 getting faster, a unison ending | 59 s, -17.6 LUFS |
| `lesnoto_under` | dark and low: the tapans turn in 7 while the hand drums turn in 9, the massive tapan is the sub (its note is 22 Hz), a cut at 26 s, a lock at 45 s | 63 s, -12.6 LUFS |
| `three_masters` | a showcase: a free call, 9/8, the three players trading turns that get shorter, fast 7/16, a choke, a cadence played three times | 56 s, -13.1 LUFS |
| `omen` | slow and heavy, led by the two tapans on the natural voice, in the hall: a heartbeat of dead strokes, a 7/8 procession with a two-second bar that gains weight, three thunder figures on the massive tapan that close in and harden, a last stroke left to ring | 67 s, -18.6 LUFS |

The mp3s of `teskoto_arc`, `three_masters` and `omen` are this package's own renders of the scores beside them, on
the natural tapan in the hall (see "A natural tapan in a hall" in AGENTS.md for what those scores set). The first two
were made before that voice existed and their `levels` were set again for it, so the hand drums stand as far under
the tapan as they did. The mp3 of `lesnoto_under` is still the piece as it was first made, with a mix of its own
(levels, places in the room and plate sends).

The `.json` next to each mp3 is the same playing as a score for this package: every stroke with its time, speed and
spot. All four pass `surdum-drums check`. A render of `lesnoto_under` plays the same performance through this
package's mix, with a different draw of the human variation, so it will not match its mp3 sample for sample. Its score
carries the `mix` keys that bring a render close to the mp3: the `levels` that put the hand drums where the mp3 has
them, and the tape and limiter settings of its master (see "Mixing" in AGENTS.md). Rendered that way it measures
-13.4 LUFS against the mp3's -12.6, with the tapan's boom (35 to 70 Hz) within half a dB. In the three older pieces,
five strokes written just outside a stroke's checked speed range were brought to the edge of the range, and six dajre
strokes that landed while the same hand was still inside a roll were left out (three in `teskoto_arc`, three in
`lesnoto_under`).

    uv run surdum-drums render examples/tracks/teskoto_arc.json -o out/teskoto_arc.wav --stems out/teskoto_stems --mp3 --jobs 2

Keep the `-o`: without it the wav goes next to the score, and `--mp3` then writes over the mp3 that is kept here.

A one-minute piece with all four drums takes a long time on one core (see "Speed" in the README): about half an hour
for the tapan alone. The dajre part of `three_masters` on its own (258 strokes, 51 s of audio from its first stroke)
takes about 16 minutes of CPU and at most 1.5 GB of memory; the dajre is played in parts of at most about 9 s of
strokes, which keeps its memory near that however long the piece is. Whole, with all four drums and `--jobs 2`, `teskoto_arc` and `three_masters` each took 27 minutes and
`lesnoto_under`, where the massive tapan plays throughout, 48 minutes, and `omen`, where it does too, 31 minutes, none with more than 3.0 GB of memory, so on a machine with less than 8 GB use `--jobs 1` or `--jobs 2`, as above. Do not commit
wav files or stems.
