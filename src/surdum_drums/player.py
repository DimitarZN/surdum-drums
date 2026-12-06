"""The player: when a stroke lands and what a hand can do, for a performance written as single strokes (when, which
drum, which stroke, how fast, where on the skin). compose.py builds on it.

What it knows comes from measured players:
  time     lesnoto 7/8 as 3+2+2; the three beats are not 3:2:2 but about 43.7 : 27.3 : 29.0 (the second short beat is
           the shorter one), the first beat of every two-bar group is held a touch longer, the tempo breathes and creeps
           up; inside a beat the subdivisions are straight (players measure 0.98, no swing); each hand sits a few ms
           ahead of or behind the grid in its own way, and what is left is about 3.5 ms of human scatter
  loudness accents, normal strokes and ghost strokes: tarabuka ghosts sit about 9 dB under the main strokes, the tapan
           switch runs a quiet stream under its accents; 15-20 dB between the softest and the hardest stroke
  hands    the tapan switch plays more strokes than the beater (55-80 % in traditional solos); tapan rolls run 8-11
           strokes a second, tarabuka finger rolls about 16.6
  form     four-bar phrases (statement, repeat, variation, fill), one drum leaves room when the other one talks
"""
import numpy as np

TATUM = 60.0 / 170 / 4            # one sixteenth at the reference tempo, 88 ms
BEATS = (6, 4, 4)                 # 3+2+2 in sixteenths
SHARE = np.array([0.437, 0.273, 0.290])


def timeline(nbars, rng, accel=0.03, breath=0.006):
    """time of every sixteenth, bar by bar"""
    t = 0.05; out = []; d = 0.0
    for b in range(nbars):
        d = 0.7 * d + rng.normal(0, breath)
        bar = 14 * TATUM * (1 - accel * b / max(nbars - 1, 1)) * (1 + d)
        sh = SHARE * bar
        if b % 2 == 0:
            sh = sh * np.array([1.015, 1.0, 1.0])
        tt = []
        for s, n in zip(sh, BEATS):
            tt += [t + i * s / n for i in range(n)]
            t += s
        out.append(tt)
    out.append([t])
    return out


class Take:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.ev = []

    def add(self, t, inst, st, v, late=0.0, scatter=0.0035, **kw):
        r = self.rng
        self.ev.append(dict(t=float(t + late + r.normal(0, scatter)), inst=inst, st=st, v=float(max(v, 0.3) * np.exp(r.normal(0, 0.07))),
                            j=float(r.uniform(-1, 1)), **kw))


def one_hand_at_a_time(ev):
    """a hand cannot land twice within its own recovery time: of two strokes too close, the harder one stays"""
    hand = lambda e: "beater" if e["st"].startswith("kukuda") else "switch" if e["inst"] == "tapan" else \
        "low" if e["st"] in ("doum", "slap") else "fingers"
    gap = dict(beater=0.14, switch=0.05, low=0.1, fingers=0.045)
    ev = sorted(ev, key=lambda e: e["t"])
    out = []
    for e in ev:
        h = hand(e)
        clash = [o for o in out[-12:] if hand(o) == h and e["t"] - o["t"] < gap[h]]
        if h == "fingers":        # the bass hand coming down takes the finger stroke with it
            clash += [o for o in out[-12:] if hand(o) == "low" and e["t"] - o["t"] < 0.03]
        if clash:
            o = clash[-1]
            if e["v"] > o["v"] and hand(o) == h:
                out.remove(o); out.append(e)
            continue
        out.append(e)
    return out
