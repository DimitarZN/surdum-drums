<p align="center"><img src="docs/cover.jpg" alt="Surdum Drums. Teskoto arc sewn as a border of Macedonian embroidery: on the left one motif for each stroke of the score, on the right the same half mirrored" width="100%"></p>

# Surdum Drums

**An agent-first studio of Balkan drums: tapan, tarabuka and dajre, solved from physics. No samples.**

A beech beater swings into a goatskin, the air shut inside the shell shoves back at both heads, a cornel switch whips
the thin skin on the far side, ten brass zils rattle on their pins, and the sound is whatever falls out of all that
when it is solved 192,000 times a second.

An agent is the player. It writes a score that says which stroke, when, and how fast the hand is moving when it lands.
The studio plays that score with a human drummer's hands, in a room, through microphones and a mix desk, and returns
the audio together with a sheet of numbers describing what was played.

There are four drums: the Macedonian **tapan** (davul), the **tarabuka** (darbuka, the goblet drum), the **dajre** (def,
the frame drum with zils), and a **massive tapan** built twice as big, 104 cm across, whose note sits at 22 Hz.

## Agent-first, with any model in any harness

Surdum Drums was designed for a player that cannot hear, and the rest follows from that.

The whole instrument is a command line and plain JSON, so there is no interface to click through.
[AGENTS.md](AGENTS.md) is the manual, and it is written to the agent as the player: the loop, every stroke, what a
human hand can and cannot do, and the idioms of the music. `check` finds every problem in a score before any audio is
rendered and lists them one per line. `describe` reports a take in numbers, so an agent can judge loudness, density,
dynamics and clicks without ears. On the same install the same score and seed give the same samples, bit for bit, so
a change in the sound is always a change the agent made.

It works with any model in any harness. Nothing in the package calls a model, asks for a key or uses the network when
it runs. If your agent can run a shell command and read what comes back, it can play these drums. That covers Claude
Code, Codex, Hermes Agent, OpenClaw, OpenCode, Cursor, Gemini CLI, Aider, Cline, Goose, Amp and Pi, and a loop of
your own, on Claude, GPT, Gemini or an open model run locally. Harnesses that follow the AGENTS.md convention pick the
manual up by themselves, and [CLAUDE.md](CLAUDE.md) points Claude Code at it.

## Listen

Four one-minute pieces for all four drums:

| piece | what it is | score |
|---|---|---|
| [Teskoto arc](examples/tracks/teskoto_arc.mp3) | a free opening, 7/8, a break with one late massive stroke, 9/8, back to 7/8 getting faster | [score](examples/tracks/teskoto_arc.json) |
| [Lesnoto Under](examples/tracks/lesnoto_under.mp3) | dark and low: the tapans turn in 7 while the hands turn in 9, the massive tapan is the sub | [score](examples/tracks/lesnoto_under.json) |
| [Three masters trading](examples/tracks/three_masters.mp3) | 9/8, the players trading turns that keep shrinking, fast 7/16, a choke, a cadence played three times | [score](examples/tracks/three_masters.json) |
| [Omen](examples/tracks/omen.mp3) | slow and heavy, led by the two tapans: a heartbeat, a 7/8 procession that gains weight, thunder on the massive tapan | [score](examples/tracks/omen.json) |

![Tab. III: Teskoto arc as a score, one mark per stroke](docs/plates/tab-3-teskoto-arc.jpg)

Short ones: [lesnoto in 7/8](examples/lesnoto_7_8.mp3), [dajre in 9/8](examples/dajre_9_8.mp3),
[one stroke on the massive tapan](examples/massive_stroke.mp3).

## Quickstart

    git clone https://github.com/DimitarZN/surdum-drums.git && cd surdum-drums
    uv sync
    uv run surdum-drums strokes
    uv run surdum-drums render examples/quick.json -o quick.wav
    uv run surdum-drums describe quick.wav

The first render compiles the solver (a minute or two); after that this one takes seconds. Python 3.10 or newer;
numpy, scipy, numba, soundfile and pyloudnorm come with it. Without uv: `pip install .` and drop the `uv run`.
Tests: `uv run --extra test pytest` (a few minutes, because they render).

**If you are an agent, whichever model you run on, read [AGENTS.md](AGENTS.md) first.** It is the manual: the loop,
the score, what a human hand can and cannot do, the idioms of the music, and how to check a take in numbers.

A score is plain JSON. Times are absolute seconds, `v` is how fast the stick or hand is moving when it lands (m/s):

```json
{
  "seed": 13,
  "variation": 1.0,
  "strokes": [
    {"t": 0.05, "inst": "tapan",    "stroke": "kukuda",  "v": 7.5},
    {"t": 0.40, "inst": "tapan",    "stroke": "prachka", "v": 9.0},
    {"t": 0.40, "inst": "darabuka", "stroke": "tek",     "v": 5.0, "th": 0.4},
    {"t": 0.62, "inst": "dajre",    "stroke": "jingle",  "v": 3.0, "pair": 2}
  ]
}
```

From Python:

```python
import surdum_drums as sd

score = sd.load("examples/quick.json")       # a path, a JSON string or a dict

if __name__ == "__main__":                   # jobs=0 starts worker processes, which import this script
    out = sd.render(score, jobs=0)           # mix [2, n] at 48 kHz, stems per drum, info; jobs=0: one process per drum
    sd.write(out, "take.wav", stems_dir="stems")
    print(sd.report(sd.describe_audio(out["mix"])))
```

`seed` picks the take: on the same install, the same seed gives the same samples, bit for bit. `variation` is the human spread, from 0
(the hands do exactly what is written) to 1 (the spread measured on real players).

## How it works

Every sound comes from a description of objects, their mass, stiffness and loss, and a loop that moves them forward
about five millionths of a second at a time. The package has no oscillators and no filters tuned to sound like a drum,
so each partial in the output can be traced to the geometry that produces it.

### The skin

A drumhead is a circular membrane, and a circular membrane can only move in a fixed family of shapes, the Bessel
modes, in which rings and spokes of the skin stay still while the patches between them heave. Tab. I below
shows sixteen of them for the tapan's bass skin, drawn the way Chladni drew his in 1787, as sand that has slid to
wherever the surface is not moving. The solver keeps every such shape up to about 4 kHz on the bass skin and 12 kHz on
the thin one, 7,397 and 14,282 of them, and treats each as a mass on a spring with its own rate of loss.

![Tab. I: the bass skin of the tapan, its first sixteen figures in sand](docs/plates/tab-1-bass-skin.jpg)

The high modes of a perfectly round and even skin are spaced so regularly that a blow bounces between centre and rim
in step, and the drum pings like a spring. Real hide is uneven in thickness and tension, so every mode here sits a
small fixed amount off its ideal pitch and each pair of twin shapes is split by up to a few hertz, which breaks the
ricochet.

### The air

Outside air rides on the skin as added mass, and it weighs more on the slow modes than on the fast ones, which is why
a 52 cm goatskin that would sound near 56 Hz in a vacuum speaks at 51. The air inside the shell behaves as a spring
for the modes that change the enclosed volume, and above that it carries standing waves along and across the cylinder,
each coupled to the skin shapes of its own symmetry through the overlap between them. That air is the only path
between the two heads of a tapan. The tarabuka's body is a horn with notes of its own and an open mouth. Sound that
leaves a drum carries energy away with it, so the modes that pump the most air are the first to die.

### The blow

A stroke is a collision that the solver works through from first touch to release. The beater is a beech rod with a
104 gram knob, modelled as a beam with bending modes and hinged at the hand. The switch is a thin cornel stick that
meets the skin at several points along its length, and because each point makes and breaks contact on its own, the
stick slaps, whips and chatters without any of that being scripted. A finger is a small mass behind a soft pad, flat
fingers land a fraction of a millisecond apart, and in a slap the heel of the palm stays on the skin.

Every point of contact follows the Hunt-Crossley law, which is soft at first touch, stiffens as the striker sinks in
and gives back slightly less than it took. How long the beater stays down, how much of the skin it mutes while it is
there and how hard each mode gets driven all follow from that collision. When the skin is pushed far enough its
tension rises with the stretch, so a hard stroke begins slightly sharp and settles as it rings.

### The shell and the brass

The skins pull on the hoop, the hoop drives the wooden wall, and the wall rings in modes of its own. The dajre's frame
is a ring with mass, held at one point on the rim by a hand that gives, so a blow rocks it. Its ten zils are domed
brass discs sitting loose on pins. The moving frame throws each disc, the disc flies until it meets its twin or the
wood, and each impact excites that disc's plate modes for as long as the metal stays in contact, which is about thirty
microseconds. The zils are solved at 768 kHz so that a contact that short still spans some two dozen steps.

### The room

The tapan has a microphone on each skin, 40 cm out. At that distance the usual far-field formula is wrong for a skin
52 cm across, so the pressure is summed over the moving surface. The other drums have one close microphone each.
Around them is a room of 5.2 by 4.1 by 2.9 metres computed by mirror images, a steel reverb plate of one metre by two
computed from its own bending modes, a tape stage that rounds off the peaks, and a limiter. A score can instead stand
the drums in a hall of 9.2 by 7.3 by 4.1 metres that rings for about 1.2 s, and can set the tapan to a heavier or a
more natural voice. AGENTS.md describes both.

### The hand

Two strokes written identically still come out different, because the model varies what a player varies: where the
beater or finger lands, how fast, how tight the grip is, which part of the knob makes contact, the tilt of the stick,
how the fingers spread in time, and how the drum swings on its strap or turns on the lap. Each of those has a part
that holds for the whole take, a part that drifts and a part that changes on every hit, and their sizes were measured
on recordings of players. A single number, `variation`, scales all of them, and at 0 the hands do exactly what
the score says. Each drum is also rendered as one continuous run, so a stroke lands on a skin that is still moving
from the one before it.

### The solver

The package is written in Python. NumPy and SciPy set the problem up, and a loop compiled by Numba does the stepping.
Each mode is advanced by symplectic Euler, a scheme whose energy error stays bounded over millions of steps, at four
times the audio rate, and each frequency is pre-warped so that it comes out where the physics puts it regardless of
the step size. Contacts are resolved inside the step. All randomness is seeded, so a score and a seed fix the output:
on one install, two renders of the same score give the same samples bit for bit, whether the drums run in one
process or in four.

### Calibration

Geometry fixes most of a drum but leaves a few numbers open, such as how lossy a goatskin is or how stiff a fingertip.
Those were fitted to studio strokes of real players, compared as pictures of energy per band per time slice. The
recordings were only measured, and none of their audio is in the package or in anything it renders. "Where it falls
short" gives the remaining distance stroke by stroke.

## The strokes

![Tab. II: the seventeen strokes, each as a waveform and a picture of its first 600 ms](docs/plates/tab-2-strokes.jpg)

| drum | stroke | speed m/s | what it is |
|---|---|---|---|
| tapan | `kukuda` | 1.5 to 11 | heavy beater on the bass skin, open: a deep steady note near 51 Hz, a soft knock on top |
| | `kukuda_dead` | 1.5 to 9 | the beater left on the skin: a short choked thump |
| | `prachka` | 1 to 16 | thin switch across the high skin: a dry crack with a short ring |
| | `prachka_tip` | 0.5 to 5 | only the switch's tip: ghost notes, drags, soft streams |
| | `prachka_buzz` | 3 to 12 | the switch pressed in after it lands: a short buzz |
| massive | the tapan's five | same | the same drum built twice as big (104 cm): a sub boom that rings for seconds |
| tarabuka | `doum` | 1 to 6.5 | flat fingers near the centre: the bass note (about 126 Hz) and the air in the goblet |
| | `tek` | 1 to 7 | right ring finger on the edge: a bright ringing crack |
| | `ka` | 1 to 7 | the left hand's tek |
| | `slap` | 2 to 6.5 | fingers whip on, the heel of the palm stays: a choked crack |
| | `ghost` | 0.5 to 3 | a light fingertip inside the edge, 8 to 12 dB under a tek |
| dajre | `dum` | 1 to 6 | fingers flat toward the centre: the low note (about 297 Hz) with a wash of zils |
| | `tak` | 1 to 4.2 | fingertip on the very edge: a short knock that throws the zils |
| | `slap` | 1 to 4.5 | fingers land and stay a moment: a muted crack |
| | `jingle` | 1 to 5 | a finger on the frame by one of the five zil pairs: mostly brass |
| | `roll` | 1 to 5 | a finger roll over the zils (`n` strokes at `rate` a second) |
| | `shake` | 0.1 to 0.8 | the frame shaken in the hand: zils only |

English names work too (`beater`, `switch`, `switch_tip` ...), and `tarabuka`, `darbuka`, `def` for the drums.
`surdum-drums strokes` prints the full list with the optional keys each stroke takes. Speeds outside the ranges are
refused: they are the ranges that were played and measured.

## Reading a take in numbers

An agent that plays these drums cannot listen back, so the package measures for it.

    surdum-drums check score.json        every problem in a score, one per line: unknown stroke, speed out of range,
                                         two strokes one hand cannot play
    surdum-drums describe score.json     the score in numbers before rendering: strokes per second, speed spread in dB,
                                         ghost share, hand clashes
    surdum-drums describe take.wav       the audio in numbers: loudness (LUFS) and level per half second, strokes found
                                         and strokes per second, softest to hardest stroke, a click check against what
                                         real strokes measure, the two most alike hits, how strongly the pattern
                                         repeats, octave balance
    surdum-drums mix stems/ -o take2.wav --gain darabuka=8
                                         the stems of a render mixed again at other levels, in seconds and without
                                         playing the drums again

## Where it falls short

The measure used here is the share of a stroke's band-by-time picture that falls inside the range of the real drum's
strokes. The last column is what a real stroke of that same drum scores when it is held against the others.

| drum | stroke | model | a real stroke |
|---|---|---|---|
| tapan | beater | 68 to 71 % | 66 % |
| | switch | 49 to 51 % | 53 % |
| tarabuka | doum | 46 to 48 % | 84 % |
| | tek | 49 to 56 % | 81 % |
| | slap | 72 to 78 % | 82 % |
| dajre | dum | 37 to 63 % | 83 % |
| | slap | 47 to 57 % | 81 % |
| | jingle | 59 to 68 % | 82 % |

The tapan row is against one studio drum, where the model scores about what a real stroke does. Against every real
tapan pooled, the beater scores 56 to 62 % (a real stroke 72 %) and the switch 71 to 73 % (70 %). The dajre ranges are
wide because two different test sets disagree.

On the tapan the real boom rings longer. At the drum the model's 51 Hz note loses about 45 dB a second whatever the
skin's own loss, and what takes that energy has not been found. The compressor on the tapan's low end holds the note
up, so in a render it falls about 25 dB a second over its first second. A real beater hit builds its low end over 28 to 32 ms, where the
model reaches its top in 11. About 70 % of real switch strokes carry a crack above 2 kHz in the first 10 ms, and the
model plays only the kind without it.

The tarabuka's tek has cells at 504 and 635 Hz that sit 10 to 14 dB outside the real range, and the tail of a real tek
varies about twice as much from hit to hit as the model's.

The dajre lacks the low thump under its skin strokes, its zils sound in the first 10 ms where real ones stay silent,
and its jingle attack is too fast. Above 4.3 m/s the tak jumps about 15 dB for a reason that has not been found, so it
is capped at 4.2.

Rendering is much slower than real time. On one core of a busy four-core server, with the solver already compiled,
one second of audio takes about 23 s for the tapan, 26 s for the massive tapan, 15 s for the dajre and 4 s for the
tarabuka. A one-minute piece for all four drums is about an hour of CPU. The drums are independent until the mix, so
`--jobs 0` runs them on separate cores and returns the same samples.

The variation was measured on one or two players per drum, so it is their spread and may not be every player's.

## Layout

    AGENTS.md           the manual for agents (CLAUDE.md points at it)
    src/surdum_drums/   drum.py (solver), kit.py (tapan, tarabuka, strokes), dajre.py + dajre2.py (the def), plate.py,
                        gesture_*.py (hit-to-hit variation), player.py (timing and phrasing), chain.py (mics,
                        rooms, plate, tape), power.py (the compressor), score.py, renderer.py, describe.py, compose.py, cli.py, data/ (parameters
                        and the reverb plate's impulse response)
    examples/           three short scores with their mp3s, quick.json, the worked example from AGENTS.md,
                        make_examples.py (writes the scores with the compose helpers)
    examples/tracks/    the four one-minute pieces: mp3 and score
    docs/cover.jpg      the picture at the top: Teskoto arc as a border of Macedonian embroidery. Each stroke of the
                        score leaves a motif on a red cloth whose net and small stars are its own repeat. The left
                        half is the score around the massive tapan's second stroke, and the right half is its mirror
    docs/plates/        the plates on this page and the script that draws them. Every picture is computed from the
                        drums: Tab. I is the bass skin's own modes, Tab. II is rendered strokes, the rest are scores
    tests/              pytest

In the physics files each parameter carries a comment saying what physical thing it is and why it has its value.

## Credits

The open numbers of the model were fitted to measurements of recordings of real players, in studios and in the field.
Those recordings were only measured: none of their audio is in this repository or in anything it renders. Thanks to
the players, and to the people who recorded them and shared the recordings.

## Licence

MIT, see [LICENSE](LICENSE).
