# Playing these drums: a guide for agents

You cannot hear what you play. This guide is how to play these drums well anyway: what each stroke is, what a human
player can and cannot do, the idioms of the music they come from, and how to check your own work in numbers. It
assumes nothing about which agent or model you are, only that you can run a command and read its output.

## The loop

    1. write a score (JSON, or Python with surdum_drums.compose)
    2. uv run surdum-drums check score.json         fix every line it prints
    3. uv run surdum-drums describe score.json      is it as dense, as dynamic, as you meant?
    4. uv run surdum-drums render score.json -o take.wav --stems stems/ --mp3 --jobs 0
    5. uv run surdum-drums describe take.wav --stems stems/
                                                    did the audio come out the way the score said?
    6. uv run surdum-drums mix stems/ -o take2.wav --gain darabuka=8
                                                    the balance between the drums, in seconds, without a new render
    7. change one thing, go to 2

These commands run inside the repository. From another folder, name the repository with `--project`, as in
`uv run --project PATH/TO/surdum-drums surdum-drums check score.json`, and run a compose script of your own the same
way: `uv run --project PATH/TO/surdum-drums python make_score.py`. `--mp3` writes an mp3 next to the wav and needs
ffmpeg.

Render short first. A bar or two tells you most of what you need, and rendering is slow (see "Speed" at the end).

## The score

```json
{
  "seed": 13,
  "variation": 1.0,
  "tail": 1.5,
  "mix": {"plate_db": 15, "lufs": -16, "master": true, "levels": {"tapan": 3.5}},
  "strokes": [
    {"t": 0.050, "inst": "tapan", "stroke": "kukuda", "v": 8.0},
    {"t": 0.050, "inst": "darabuka", "stroke": "doum", "v": 4.4},
    {"t": 0.315, "inst": "darabuka", "stroke": "tek", "v": 4.2, "th": 0.4}
  ]
}
```

Top level:

| key | meaning | default |
|---|---|---|
| `strokes` | the list of strokes, any order | required |
| `seed` | which take; the same seed gives the same samples | 13 |
| `variation` | hit-to-hit human variation of the hands, sticks and drum, 0 (exactly as written) to 1 (a real player's), at most 1.5. At 0 the drum's rough surfaces (fingertip ridges, the knob's wood) still flicker differently on every stroke, so repeats differ slightly in the top end | 1.0 |
| `tail` | seconds rendered after the last stroke | 1.5, or 3.5 with the massive tapan |
| `duration` | total length in seconds, instead of last stroke + tail | |
| `mix` | see "Mixing" | |
| `tapan_voice` | `"heavy"` sets the tapan and the massive tapan up to hit harder, see "A heavier tapan"; `"natural"` is the tapan as a recording of a player hears it, see "A natural tapan in a hall" | `"plain"` |
| `title`, `notes`, `version` | free text, ignored by the renderer | |

Each stroke: `t` (seconds from the start, absolute, at most 600), `inst`, `stroke`, `v` (speed of the beater, stick or
hand when it lands, m/s), and the optional keys below. `st` and `speed` are accepted as other names for `stroke` and
`v`, and `note` and `comment` as free text on a stroke. Any other key is refused, on a stroke and at the top level, so
a typo cannot pass silently. `pair` and `n` take whole numbers.

| drum | optional keys |
|---|---|
| tapan, massive | `j`: -1 to 1, where the stick lands round the player's usual spot (0 = the spot). At variation 1 the player's own aim takes over |
| tarabuka | `th` on tek, ka and ghost: the angle round the skin in radians. 0.4 is where the right hand plays tek, 2.6 the left hand's ka |
| dajre | `r` (0 to 0.97 of the radius) and `th` on dum, tak, slap; `pair` (0 to 4) on jingle; `n`, `rate`, `cresc` on roll; `dur`, `f` on shake; `j` (0 to 1) how loosely the hand aims |

## The vocabulary

Run `surdum-drums strokes` for the list with speed ranges. What the strokes are for:

**Tapan** (two skins, one beater, one switch; the drum hangs from the player's shoulder):
- `kukuda`, the beater on the bass skin: the beat. A deep note near 51 Hz. 7 to 9 m/s is a full stroke, 4 to 6 a
  normal one, under 3 a soft one.
- `kukuda_dead`: the beater left on the skin, a short thump. Use it before a turn in the phrase.
- `prachka`, the switch on the high skin: everything between the beats, accents at 10 to 14 m/s.
- `prachka_tip`: the switch's tip only, 1.5 to 2.5 m/s, for ghost notes and the quiet stream under the accents.
- `prachka_buzz`: the switch pressed in, a buzz; an ornament on a strong offbeat, not a groove stroke.

**Massive tapan**: the same five strokes on the same drum built twice as big (104 cm). It is the sub. It rings for
seconds: a stroke every bar or two is plenty, and leave space after it.

**Tarabuka** (goblet drum on the lap):
- `doum`: the bass, the right hand flat near the centre. 3.5 to 5 m/s.
- `tek`: the right ring finger on the edge (`th` 0.4). `ka`: the same from the left hand (`th` 2.6), a little softer.
- `slap`: a choked, cracked accent. Use it as punctuation, not every bar.
- `ghost`: fingertip taps 1.2 to 2 m/s that keep the hands moving between the main strokes.

**Dajre** (frame drum with five pairs of zils, held in one hand, played with the fingers of both):
- `dum` low note and zil wash; `tak` edge knock, never above 4.2 m/s; `slap` muted accent; `jingle` mostly brass
  (pick the zil pair with `pair`); `roll` a run of jingles at `rate` a second; `shake` zils alone.

## What a human hand can and cannot do

The validator enforces the first rule; the rest are what makes it sound like a player.

- **One hand, one stroke at a time.** A hand cannot land again inside its recovery time: tapan beater 140 ms, switch
  50 ms; tarabuka and dajre bass hand (doum, slap, dum) 100 ms, fingers (tek, ka, ghost, tak, jingle) 45 ms. A
  tarabuka finger stroke that lands less than 30 ms after the bass hand is taken by it. A dajre roll keeps the fingers
  busy for its whole length. `compose.two_hands(strokes)` fixes a list by keeping the harder of two strokes of one
  hand and dropping a finger stroke the bass hand takes. `check` reports these clashes together with every other
  problem in the score, in one pass.
- **Two hands can land together.** Beater and switch at the same moment is a normal tapan accent; a flam is the switch
  10 to 15 ms before the beater. Doum and ka at the same instant is fine on the tarabuka, in either order in the file.
- **Rolls have speeds.** Tapan switch rolls run 8 to 11 strokes a second; tarabuka finger rolls about 16.6 a second,
  alternating tek and ka; dajre rolls the same. Faster than that is not a person.
- **Nobody hits twice the same.** Leave `variation` at 1. Also vary the written speeds: a good player writes 15 to 20
  dB between a drum's softest and hardest stroke (`describe score.json` prints it per drum as `spread db`), and
  accents, normal strokes and ghosts are three different levels, not one.
- **Timing is not a grid.** Masters play the sixteenths inside a beat straight (no swing), but each hand sits a few ms
  ahead or behind (the beater a touch late, the switch a touch early), with about 3.5 ms of scatter on top.
  `compose.feel(strokes, seed)` does exactly that, from the measured values.

## Idioms

- **Aksak metres.** 7/8 (lesnoto) is 3+2+2, and the beats are not 3:2:2: they measure 43.7 : 27.3 : 29.0 % of the bar
  (the second short beat is the shorter one), and the first beat of the first bar of every pair is held 1.5 % longer.
  9/8 (cocek) is 2+2+2+3 with the long beat a touch short of 3:2 (2 : 2 : 2 : 2.95). `compose.aksak(bars, "7/8")`
  gives you the sixteenths with all of that, and a tempo that breathes and creeps up; `accel=0, breath=0` for a strict
  grid. It holds the first beat of every other bar 1.5 % longer in every metre, 9/8 included.
- **Tapan.** Beater on the beats (in 7/8 the sixteenths 0, 6, 10; the first is the accent), the switch on the offbeats
  and in streams; in traditional solos the switch plays 55 to 80 % of the strokes. Ornaments: the flam on a phrase
  start, a drag (two switch tips 34 and 68 ms before a stroke), a dead beater stroke before a turn, a switch roll rising
  into the next bar.
- **Tarabuka.** Doum on the beats, tek and ka between, ghosts filling the gaps about 9 dB under the main strokes (in
  speed, about a third of a tek). A finger roll at 16.6 a second into the downbeat ends a phrase.
- **Dajre.** Dum and tak carry the metre; jingles and short rolls mark the ends of phrases; a shake is a colour.
- **Phrases.** Four bars: state an idea, repeat it with one change, answer it, fill. In real solos the same bar seldom
  comes back unchanged.
- **Leave room.** When one drum plays a fill or a solo, the others thin out to the beats or stop. Silence before a big
  stroke makes the stroke. The massive tapan wants the most room of all.

## Mixing

With no `mix` key every drum stands at its physical level, which suits a piece the tapan leads. A piece in which the
hand drums carry a part needs `levels`, as described under the table.

| `mix` key | meaning | default |
|---|---|---|
| `levels` | dB per drum on top of its physical level at the mic (`{"dajre": -3}`) | tapan and massive +3.5, others 0 |
| `plate_db` | how far the reverb plate sits under the dry sound, dB (more = drier) | 15 (the stroke demos used 22) |
| `room` | where every drum of the piece stands: `"box"`, a small damped room, or `"hall"`, a larger one that rings for about 1.2 s, see "A natural tapan in a hall" | `"box"` |
| `lufs` | the loudness the master pushes towards | -16 |
| `master` | tape, limiter, loudness push; false = just trimmed and peaked to -1 dB | true |
| `hand_tape_db` | the tarabuka and the dajre each go through a tape stage of their own before the mix, which rounds this many dB off the drum's hardest peak and puts the peak back where it was | 0 (off) |
| `tapan_tape_db` | the same stage for the tapan and the massive tapan, each on its own | 0 (off) |
| `tape_db` | how many dB the master's tape may round off the hardest peak on the way to `lufs` | 3 with a tapan, 2 without |
| `limiter_db` | how many dB the master's limiter may take off a peak to reach `lufs` once the tape is at its cap | 0 (the limiter only catches what is left) |

All drums are physically calibrated: each stem is the pressure at its microphone 40 cm away, so the levels between
drums are real before you touch them. The tapan's low end goes through a keyed parallel compressor (open after a beater
stroke, shut for a lone switch stroke). Placement is fixed: tapan near the centre (one mic per skin), tarabuka a little
left, dajre right. A stem (`--stems`) is one drum with its room, after its `levels` and before the plate and the
master. Every stem is as long as the whole piece, so they line up, and all of them are scaled by one common number
that puts the loudest stem's peak at -1 dBFS. Summed, they are the dry mix. Their levels against each other are the
balance in the mix, but a stem's own level moves when another drum becomes the loudest: raise the massive tapan and
every other stem comes out quieter. `describe take.wav --stems stems/` prints each stem's loudness and how many dB it
sits under the loudest one.

At the physical levels a tarabuka's loudest stroke stands about 18 dB under a tapan's beater and a dajre's about 23 dB
under. That is how the drums stand beside each other in a room, and beside a busy tapan the hand drums are close to
inaudible. When they have to be heard as players of their own, bring them forward with `levels`. Two of the pieces in
`examples/tracks` do it fully: `three_masters` and `lesnoto_under` keep the tarabuka 3 to 4 dB under the tapan in
loudness, the dajre 6 to 8 under and the massive tapan 2 to 3 under, which takes +15 to +20 dB on each hand drum
beside the plain tapan and about 7 dB more beside the natural voice with its tape, which is louder at the same level
(`three_masters.json`: tarabuka +26.9, dajre +26.1, massive +11.1). `teskoto_arc` is led by the tapan and lifts them
less, tarabuka +16.8 and dajre +13.5, which leaves them 12 and 15 dB under it.

Hand drums brought that far forward need `hand_tape_db` as well. A tarabuka stroke is a spike that stands about 30 dB
over the drum's own loudness, where a tapan stroke stands about 15 over its own. Raised raw, the spikes become the
highest peaks of the mix, the master has to leave room for them, and everything under them comes out quieter:
`three_masters` on the plain voice with levels alone measured -18.1 LUFS with the tapan's boom 4 dB lower than in the
finished piece, a tapan that has lost its low end. With `"hand_tape_db": 2, "tape_db": 3.5, "limiter_db": 4,
"lufs": -13` the same stems come out at -13.5 LUFS with the boom where it belongs. The three track scores carry the
keys their mixes use, and `mix` takes all of them (`--hand-tape-db`, `--tapan-tape-db`, `--tape-db`, `--limiter-db`,
`--lufs`), so they can be tried on a render's stems in seconds. Watch `loudness lufs` and `crest db` in `describe`: a crest near 17 dB on
a full piece says the peaks belong to spikes and the body is low, 12 to 15 is where the finished pieces sit.

### A heavier tapan

`"tapan_voice": "heavy"` at the top level of a score sets the tapan up to hit harder, and the massive tapan with it.
The skin stays as it is and so does its note, 51 Hz. The beater lands on half the contact radius, a shorter and
sharper blow. The shell answers the blow seven times as strongly. The parallel compression on the low end is 6 dB
stronger, takes in everything under 260 Hz where the plain voice stops at 140, and stays open 1.2 s after a beater
stroke where the plain voice gives it half a second.

Measured on single beater strokes against the plain voice, the boom between 35 and 70 Hz starts at the same level and
lasts longer: over its first 0.9 s the note dies at 17 dB a second where the plain one dies at 25 (on the massive
tapan 4 against 7). Both are the note as the compression holds it; the bare drum's note loses about 45. The
body between 70 and 500 Hz gains 2 to 4 dB. The knock between 1 and 2 kHz gains about 11 dB and the band above it 4
to 6, which brings the attack there to within about 3 dB of studio recordings of beater strokes. From 250 to 500 Hz a
beater stroke still sits roughly 10 dB under the recordings on either voice.

The slower decay costs silence. Under the heavy voice a dead beater stroke does not quiet a ringing drum: measured on
single strokes, the gap after one is 9 to 14 dB louder on the tapan than with no dead stroke at all, and 2 to 4 dB
louder on the massive tapan. A stop written straight after a roll is therefore not a stop: a 0.7 s rest before a
unison hit has measured about 2 dB over the average level of the section before it. These drums have no hand that
damps a skin, so put a rest after strokes that have had a second or two to die.

`tapan_tape_db` does for the two tapans what `hand_tape_db` does for the hand drums. The rounding also puts harmonics
at 153 and 255 Hz over the 51 Hz note, and those carry the boom on speakers too small to play the note itself.

A piece led by the low drums wants a drier plate. Nothing under 180 Hz is sent to the plate, while the plate's level
is set against the loudness of the whole mix, so the more of a piece sits in the low end, the louder the plate stands
against the part of the mix it answers. At the default 15 it stood 3 dB under that part in a piece where the hand drums
carry the mids and 3 dB over it in a piece led by the two tapans on the heavy voice. `plate_db` 21 put it back under.

### A natural tapan in a hall

`"tapan_voice": "natural"` is the heavy voice's drum heard the way a recording of a tapan player hears it, and
`"room": "hall"` under `mix` is the room it was made for. Measured against recordings of mallet strokes, the plain
and the heavy skins keep ringing between 250 Hz and 3 kHz for several times as long as a real tapan's, and the small
room's tail falls three to five times as fast as a recorded one. This voice and the hall close both gaps.

What the voice changes, and why:

- The skins lose their upper partials as fast as hide does. Between 250 Hz and 3 kHz a mallet stroke on a real tapan
  is a thud that drops 20 dB in 20 to 60 ms. The plain skins ring on for several times that, as a sheet of metal would.
- The skins are stiffer under stretch, so the note of a hard hit starts about 20 cents sharp and sags.
- The mics stand edge-on to the skins, where a listener in front of the player stands. The bass skin has over a
  hundred partials under 500 Hz and only a handful of them move the whole skin in rings. A mic near the skin's axis
  hears those few and cancels the rest, the ones with waves running round the rim, so the stroke comes out as a few
  separate tones. Edge-on they are all heard and the stroke is one filled body from the note up to about 1 kHz.
- The pickup is the bass-side mic with a quarter of the thin-stick side, and nothing squeezes the low end.
- The wall answers the blow seven times as strongly below 1 kHz, as on the heavy voice, and two and a half times
  above it, and the wash of the knob's rough wood is a tenth of the plain voice's. A real mallet stroke
  has no more top than that.
- The knob's rough wood also makes the force on the skin flicker, and that flicker goes down to a tenth with the
  wash. It adds nothing under 4 kHz, and above it it jolts the force by up to a fifth from one sample to the next.
  The wash covers those jolts on the other voices. Left at full under a wash of a tenth they stand out as short
  snaps at 10 to 20 kHz on every mallet hit.
- The sticks' own sound takes the mics' angle. A stick swung at a skin pushes air along the skin's axis and almost
  none to the side, so mics standing edge-on hear next to nothing of it. Heard as if from straight in front, the stop
  of the knob as it lands was a tick a tenth of a millisecond long on every mallet stroke, about 35 dB under the hit;
  with the angle it sits 47 dB under on the tapan and 56 on the massive tapan. The switch loses about 3 dB above
  8 kHz in its first 30 ms for the same reason.

The voice is trimmed to the loudness the heavy tapan has in a phrase, so the `levels` of a score written for the
heavy voice hold for the hand drums (within 1 dB on `omen`). The massive tapan takes the same trim and comes out
about 6 dB lower against the tapan than under the heavy voice. Raising it back by that much put 62% of a mix's
energy under 35 Hz against 35% before and cost the rest of the mix 2 dB, so leave it where the drum puts it unless
the piece wants the sub.

The hall is 9.2 by 7.3 by 4.1 m with harder walls than the small room. Recordings of tapan players carry a quiet
tail after every stroke that falls 40 to 55 dB a second at the same rate in every band from 250 Hz to 4 kHz, which is
a room that rings for 1.1 to 1.4 s. In the small room the same stroke falls 120 to 280 dB a second, and next to a
recording it sounds like a drum in a box. In the hall it falls about 40. Every drum of the piece stands in the room
the score names. With the hall the plate is not needed: `omen` has `plate_db` 60, which is as good as off.

`examples/tracks/omen.json` carries this: the natural voice, the hall, the plate off, `tapan_tape_db` 6, and `tape_db`
3 with `limiter_db` 3. The switch sits 8 to 10 dB under the mallet on this voice where the heavy voice has it 4 dB
under; recordings that have both strokes run from 18 dB under to 4 dB over.

With nothing squeezing the low end, the tapan's peaks stand about 6 dB higher over its body than on the heavy voice,
and the master's limiter is not asked to take that back. `omen` asks for -12.5 LUFS and comes out at -18.6 with a
crest of 17 dB, where the heavy voice gave -13.5. Raise `limiter_db` for loudness at the cost of the hits.

Finding the balance does not take a new render. `uv run surdum-drums mix stems/ -o take2.wav --gain darabuka=8
--gain dajre=6` mixes the stems of a render again in a few seconds, each gain in dB on top of the level that stem
already has, with the default plate and master unless told otherwise. With no gains and the mix keys of the score
it gives back the mix of the render the stems came from. `describe take.wav --stems stems/` shows where each drum stands
before the gains, and the gains move those numbers one for one. When the balance is right, write it into the score so
the next render comes out the same: add each gain to that drum's value in `levels`, counting the defaults in the table,
so a massive tapan raised by 8.7 dB is `"massive": 12.2`.

## Checking your work without ears

`surdum-drums describe take.wav` (or `describe_audio` in Python) prints, among others:

| number | what to look for |
|---|---|
| `clipped samples` | 0 |
| `click check` | `worst stroke jump`: the largest sample-to-sample step over the stroke's own peak. Real hand strokes 0.18 to 0.22 (studio maximum 0.45), tapan beater 0.06, switch 0.25; above 0.5 on a skin stroke is a click. Zils and other bright strokes step further by nature, so they are counted (`bright strokes not judged`) but not flagged. `possible clicks at s` should be empty |
| `strokes found`, `strokes per second` | the strokes that stand out in the audio: a flam or two drums landing together count once, and soft strokes under a loud ringing drum are often not found. Compare with `describe score.json`, which counts every written stroke |
| `softest to hardest db`, `dynamic range p5 p95 db` | the spread of the stroke peaks in the audio. With several drums it mixes their levels; describe one drum's stem (`--stems`) to see that drum's own dynamics, and compare takes of the same score |
| `quiet share` | share of strokes 6 dB or more under the median: your ghosts. 0 means you wrote none, or wrote them too loud |
| `level per half second db` | the shape of the piece over time: does it build where you meant? It follows the loudest drum, which is the tapan's beater whenever the tapan plays |
| `loudness lufs` | about -16 after the master for a full piece. The master's push is capped at 9 dB, so a short or sparse piece comes out quieter (`examples/quick.json`, four tarabuka strokes, measures -25) |
| `repetition: most alike two hits` | correlation of the two most alike hits. 1.0000 would be two identical copies; the drums' rough surfaces keep even repeated strokes at variation 0 slightly apart in their top end, so expect up to about 0.99 |
| `stems` (with `--stems DIR`) | each drum's loudness in LUFS and its level in dB under the loudest drum: the balance between the drums |
| `repetition: pattern repeat strength` | 1 is a loop repeated exactly; a played groove sits lower |
| `octave bands db` | the balance: a tapan piece has most of its energy at 31 to 63 Hz |

`describe score.json` asks the same questions of the score before anything is rendered: counts per stroke, strokes per
second in each second, the spread of the written speeds in dB (`spread_db`, p95 over p5), the ghost share, the switch
share, the hand clashes.

A good habit: after each render, write down the three numbers you meant to change and check that they moved, and that
nothing else did.

## Worked example: from an empty file to eight bars

`examples/eight_bars.py` is the whole thing; here it is step by step.

**1. The grid.** Eight bars of 7/8, measured beat shares, the tempo breathing:

```python
from surdum_drums import compose as c
bars = c.aksak(8, "7/8", seed=8)     # bars[b][k] = time of sixteenth k of bar b; beats on k = 0, 6, 10
```

**2. The parts.** Tapan: beater on the beats, switch between, tips under. Tarabuka: doum on the beats, tek and ka
between, ghosts in the gaps. Every fourth bar is a fill: the second half drops out and both drums roll into the next
downbeat at their own rates. The phrase pushes harder as it goes (`lift`).

```python
s = []
for b, g in enumerate(bars[:-1]):
    fill = b % 4 == 3
    lift = 0.85 + 0.15 * (b / 7)
    for k, w in ({0: 1.0, 6: 0.62, 10: 0.46} if not fill else {0: 1.0, 6: 0.7}).items():
        s.append(c.stroke(g[k], "tapan", "kukuda", 8.5 * w * lift))
    # ... switch, tips, tarabuka cell and ghosts: see examples/eight_bars.py
    if fill:
        s += c.roll("tapan", n=6, rate=10.0, end=bars[b + 1][0], v=(4.0, 12.0))
        s += c.roll("darabuka", n=7, rate=16.6, end=bars[b + 1][0], v=(1.8, 5.0))
end = bars[-1][0]
s += [c.stroke(end - 0.013, "tapan", "prachka", 12.0), c.stroke(end, "tapan", "kukuda", 9.0),
      c.stroke(end, "darabuka", "doum", 5.0)]                   # a flam and a doum on the last downbeat
s = c.two_hands(c.feel(s, seed=8))
score = c.score(s, seed=8, variation=1.0, tail=1.5)
```

**3. Check the score before rendering** (`uv run python examples/eight_bars.py --score`):

```
strokes: 167
span s: 9.616
counts:
  darabuka: doum 17, ghost 26, tek 28, ka 20
  tapan: kukuda 23, prachka_tip 20, prachka 33
strokes per second: 17.26
strokes in each second: [15, 17, 15, 18, 20, 15, 17, 17, 17, 16]
speed m s:
  darabuka:
    min: 1.38
    max: 5.91
    spread db: 10.3
  tapan:
    min: 1.77
    max: 13.51
    spread db: 16.3
ghost and tip share: 0.28
tapan switch share: 0.7
hand clashes: 0
```

The tapan's written speeds span 16 dB and the tarabuka's 10: inside what players do. No hand clashes.

**4. Render and measure** (`uv run python examples/eight_bars.py`):

```
expected solver time, about: tapan 258 s of CPU (11.2 s of audio, 76 strokes), darabuka 45 s of CPU (11.2 s of audio, 91 strokes)
playing tapan: 76 strokes, 11.2 s of audio
tapan done: 11.2 s of audio in 305 s of CPU
playing darabuka: 91 strokes, 11.2 s of audio
darabuka done: 11.2 s of audio in 53 s of CPU
duration s: 11.725
true peak dbtp: -1.0
loudness lufs: -14.7
crest db: 13.3
clipped samples: 0
level per half second db: [-14.4, -14.6, -11.7, -15.5, -17.0, -13.9, -14.3, -12.8, -13.9, -14.0, -14.4, -14.8,
                           -12.3, -15.3, -12.9, -13.4, -15.3, -13.3, -13.3, -11.8, -20.8, -38.0, -60.2]
strokes found: 65
strokes per second: 5.92
dynamic range p5 p95 db: 14.5
click check: worst stroke jump 0.134, median 0.038, possible clicks at s: [], verdict: no clicks found
repetition: most alike two hits 0.9902 (at 4.228 and 5.43 s), identical hits: False,
            pattern repeats every s: 1.2, pattern repeat strength: 0.32
octave bands db: 31 Hz -16.3, 63 Hz -0.6, 125 Hz -10.3, 250 Hz -21.4, 500 Hz -22.1, 1 kHz -24.3, 2 kHz -31.0,
                 4 kHz -37.5, 8 kHz -46.3
```
(abridged; it took 9.6 minutes on a busy server)

**5. Read it.** What the numbers say, read the way you would read them:

- **Clean.** No clipped samples, true peak -1.0 dB, the worst stroke jump 0.134 (a real switch stroke measures about
  0.25): no clicks.
- **Played, not looped.** The pattern comes back every 1.2 s, one bar of 7/8 at this tempo, with strength 0.32: the
  bar returns, varied. The two most alike hits correlate 0.990; none are copies.
- **The right weight.** Most of the energy sits at 63 Hz, with 125 Hz 10 dB under: the tapan's boom carries the
  piece, as it should.
- **Fewer strokes heard than written** (65 found, 167 written): the beats and accents stand out; the tips and ghosts sit
  under the tapan's ring and are not counted on their own. That is the intended texture. If you wanted the ghosts to
  read as strokes, the place to look is `quiet share` on the tarabuka stem (`--stems`).
- **It does not build.** The level per half second stays within 5 dB for ten seconds: the `lift` from 0.85 to 1.0 is
  only 1.4 dB of speed. The level per half second follows the tapan's beater, because one beater stroke fills its
  half second with its boom, so a build has to start in the beater itself: fewer beater strokes in the first bars,
  and much softer ones, with a lift as low as 0.3 on the beater (at 0.6 each boom still fills its half second nearly
  as loud as a full one), and the tarabuka coming in at bar 3. The tarabuka's written spread (10.3 dB) is also under
  the 15 to 20 dB a player writes: softer
  ghosts or harder accents would open it.

Change one of those, render again, and check that the number you meant to move moved.

## Speed

The solver is slow: it moves thousands of modes per skin, with contacts resolved inside each sample. Measured on one
core, already compiled: one second of tapan costs about 23 s of CPU, massive tapan 26 s, dajre 15 s, tarabuka 4 s.
Each drum is played only from shortly before its own first stroke (a quarter of a second before it, when that stroke
comes later than one second into the piece), so a drum that comes in late costs only the time it plays. For the tapan,
the massive tapan and the tarabuka the samples are the same as a render from the start, to rounding. The dajre's zils
are the exception: they are still settling on their pins when the first stroke comes, how far they have settled
depends on how long the drum has waited, and their bouncing after the stroke follows from where they were. A dajre
that comes in late therefore plays another take of its zils than a render from the start would. The first render in a
fresh install also compiles the solver (a minute or two, cached afterwards).

Memory: a worker playing one drum of a 20 s piece needs about 0.5 to 1.2 GB. The dajre needs the most, about 115 MB
per second of its audio, so a dajre part longer than 12 s is played in parts of at most about 9 s of strokes, cut in
the widest gaps between strokes, each started on a drum at rest and added back at its place; that keeps it under about
1.5 GB however long the piece is (measured: 51 s of dajre audio in one run, peak 1.5 GB). The zils are the one thing
this changes: at each cut the zils start from rest, where in one long run they would still be moving from the stroke
before. Plan for it:

- Sketch in one or two bars. Render the whole piece once you are sure.
- `--jobs 0` plays the drums side by side, one process per drum, up to the machine's cores. The samples are the same
  as with one process; a piece for four drums finishes in about the time its slowest drum takes.
- With `--jobs 0` each drum's worker needs its own memory (see above): four drums of a 20 s piece need about 3 to 4 GB
  together. Use `--jobs 2` on a small machine.
- A long render will outlive most tool timeouts. Start it in the background and come back:
  `nohup uv run surdum-drums render piece.json -o piece.wav --stems stems --jobs 0 > render.log 2>&1 &`
  Its first line gives the expected CPU time of each drum, then a line comes as each drum is done
  (`tapan done: 20.8 s of audio in 480 s of CPU`) and a summary at the end; the wav appears only when the whole
  piece is done.
