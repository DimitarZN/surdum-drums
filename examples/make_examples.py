"""Writes the three example scores in this folder with the compose helpers (the JSON files are the result; edit either).

    uv run python examples/make_examples.py
"""
import json
import os

from surdum_drums import compose as c

HERE = os.path.dirname(os.path.abspath(__file__))


def lesnoto():
    """two bars of lesnoto (7/8 as 3+2+2) for tapan and tarabuka, landing on the next downbeat"""
    bars = c.aksak(2, "7/8", seed=4)
    end = bars[-1][0]
    s = []
    beater = [{0: 1.0, 6: 0.62, 10: 0.46}, {0: 1.0, 6: 0.62, 10: 0.5, 13: 0.32}]
    switch = [{4: 0.8, 8: 0.85, 12: 0.95}, {2: 0.6, 4: 0.8, 8: 0.85, 12: 0.9}]
    dar = [{0: ("doum", 1.0), 3: ("tek", 0.7), 5: ("ka", 0.42), 6: ("doum", 0.8), 8: ("tek", 0.8), 11: ("ka", 0.45), 12: ("tek", 0.85)},
           {0: ("doum", 1.0), 3: ("tek", 0.75), 6: ("doum", 0.8), 8: ("slap", 0.95)}]
    for b, g in enumerate(bars[:-1]):
        for k, w in beater[b].items():
            s.append(c.stroke(g[k], "tapan", "kukuda", 8.5 * w * 0.9))
        for k, w in switch[b].items():
            s.append(c.stroke(g[k], "tapan", "prachka", 13.5 * w * 0.85))
        for k in (1, 7, 11):
            if k not in switch[b] and k not in beater[b]:
                s.append(c.stroke(g[k], "tapan", "prachka_tip", 2.0))          # ghost taps under the accents
        vel = dict(doum=4.4, tek=6.0, ka=6.0, slap=5.0)
        for k, (st, w) in dar[b].items():
            e = c.stroke(g[k], "darabuka", st, vel[st] * w * 0.9)
            if st in ("tek", "ka"):
                e["th"] = 0.4 if st == "tek" else 2.6
            s.append(e)
        for k in (1, 9):
            if k not in dar[b]:
                s.append(c.stroke(g[k], "darabuka", "ghost", 1.5, th=2.6))   # about 9 dB under the teks
    s += c.roll("darabuka", n=5, rate=16.6, end=end, v=(1.8, 4.5))               # finger roll into the downbeat
    s += [c.stroke(end - 0.013, "tapan", "prachka", 12.0), c.stroke(end, "tapan", "kukuda", 8.5), c.stroke(end, "darabuka", "doum", 4.6)]
    s = c.two_hands(c.feel(s, seed=4))
    return c.score(s, seed=4, variation=1.0, tail=1.2, title="lesnoto: two bars of 7/8, tapan and tarabuka")


def dajre():
    """two bars of 9/8 (2+2+2+3) on the dajre: dum, taks, a jingle, a finger roll into the last dum"""
    bars = c.aksak(2, "9/8", seed=2, accel=0.0)
    s = []
    for b, g in enumerate(bars[:-1]):
        s += [c.stroke(g[0], "dajre", "dum", 4.2), c.stroke(g[2], "dajre", "tak", 1.8), c.stroke(g[4], "dajre", "tak", 3.0),
              c.stroke(g[6], "dajre", "tak", 2.2), c.stroke(g[8], "dajre", "dum", 3.6), c.stroke(g[10], "dajre", "tak", 2.8),
              c.stroke(g[12], "dajre", "slap" if b else "dum", 3.0 if b else 3.4)]
        if b == 0:
            s += [c.stroke(g[14], "dajre", "jingle", 3.0, pair=1), c.stroke(g[16], "dajre", "tak", 2.6)]
        else:
            s.append(dict(t=g[14], inst="dajre", stroke="roll", v=3.2, n=5, rate=16.6, cresc=0.4))
    s.append(c.stroke(bars[-1][0], "dajre", "dum", 4.6))
    s = c.two_hands(c.feel(s, seed=2))
    return c.score(s, seed=2, variation=1.0, tail=1.2, title="dajre: two bars of 9/8")


def massive():
    """one stroke on the massive tapan (the same drum built twice as big, 104 cm), left to ring"""
    return c.score([c.stroke(0.05, "massive", "kukuda", 8.0)], seed=1, variation=1.0, tail=4.0, mix=dict(plate_db=18),
                   title="massive tapan: one stroke, ringing out")


if __name__ == "__main__":
    for name, fn in (("lesnoto_7_8", lesnoto), ("dajre_9_8", dajre), ("massive_stroke", massive)):
        with open(os.path.join(HERE, name + ".json"), "w") as f:
            json.dump(fn(), f, indent=1)
        print("wrote", name + ".json")
