"""The worked example in AGENTS.md: eight bars of lesnoto (7/8) for tapan and tarabuka, written from an empty file,
checked, rendered and measured without listening.

    uv run python examples/eight_bars.py            # writes examples/eight_bars.json, renders eight_bars.wav, prints the numbers
    uv run python examples/eight_bars.py --score    # only write and check the score (costs nothing)
"""
import json
import os
import sys

import surdum_drums as sd
from surdum_drums import compose as c

HERE = os.path.dirname(os.path.abspath(__file__))

bars = c.aksak(8, "7/8", seed=8)            # 8 bars, 14 sixteenths each, beats on 0, 6, 10
s = []
for b, g in enumerate(bars[:-1]):
    fill = b % 4 == 3                        # every fourth bar is a fill
    lift = 0.85 + 0.15 * (b / 7)             # the phrase pushes a little harder as it goes
    # tapan: beater on the three beats (the first is the accent), switch between, ghost tips under
    for k, w in ({0: 1.0, 6: 0.62, 10: 0.46} if not fill else {0: 1.0, 6: 0.7}).items():
        s.append(c.stroke(g[k], "tapan", "kukuda", 8.5 * w * lift))
    for k, w in {4: 0.8, 8: 0.85, 12: 0.95}.items():
        if not (fill and k > 6):
            s.append(c.stroke(g[k], "tapan", "prachka", 13.5 * w * lift))
    for k in (2, 9, 13):
        if not (fill and k > 6):
            s.append(c.stroke(g[k], "tapan", "prachka_tip", 2.0))
    if fill:                                 # a switch roll, 10 a second, rising into the next bar
        s += c.roll("tapan", n=6, rate=10.0, end=bars[b + 1][0], v=(4.0, 12.0))
    # tarabuka: doum on the beats, tek and ka between, ghosts about 9 dB under (speed about a third)
    cell = {0: ("doum", 4.4), 3: ("tek", 4.2), 5: ("ka", 2.6), 6: ("doum", 3.6), 8: ("tek", 4.8), 11: ("ka", 2.7), 12: ("tek", 5.1)}
    for k, (st, v) in cell.items():
        if fill and k > 6:
            continue
        e = c.stroke(g[k], "darabuka", st, v * lift)
        if st in ("tek", "ka"):
            e["th"] = 0.4 if st == "tek" else 2.6
        s.append(e)
    for k in (1, 7, 9, 13):
        if k not in cell and not (fill and k > 6):
            s.append(c.stroke(g[k], "darabuka", "ghost", 1.6, th=2.6))
    if fill:                                 # finger roll, 16.6 a second, into the next downbeat
        s += c.roll("darabuka", n=7, rate=16.6, end=bars[b + 1][0], v=(1.8, 5.0))
end = bars[-1][0]
s += [c.stroke(end - 0.013, "tapan", "prachka", 12.0), c.stroke(end, "tapan", "kukuda", 9.0), c.stroke(end, "darabuka", "doum", 5.0)]
s = c.two_hands(c.feel(s, seed=8))           # a player's own timing, and one hand cannot be in two places
score = c.score(s, seed=8, variation=1.0, tail=1.5, title="eight bars of lesnoto, tapan and tarabuka")

path = os.path.join(HERE, "eight_bars.json")
with open(path, "w") as f:
    json.dump(score, f, indent=1)
sd.validate(score)                           # raises ScoreError with every problem, one per line
print(sd.report(sd.describe_score(score)))
if "--score" in sys.argv:
    sys.exit(0)

out = sd.render(score, progress=print)
sd.write(out, os.path.join(HERE, "eight_bars.wav"))
print(sd.report(sd.describe_audio(out["mix"])))
