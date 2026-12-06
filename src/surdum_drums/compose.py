"""Helpers for writing scores, taken from the player (player.py), which plays from measured players.

    from surdum_drums import compose as c
    bars = c.aksak(8, "7/8")                     # 8 bars of lesnoto, 14 sixteenths each, measured beat shares
    s = [c.stroke(bars[0][0], "tapan", "kukuda", 8.0)]
    s += c.roll("darabuka", n=6, rate=16.6, end=bars[1][0], v=(1.8, 5.0))
    s = c.two_hands(c.feel(s, seed=3))
    score = c.score(s, seed=3)

What the numbers are (player.py, measured on recordings of players):
  7/8 lesnoto as 3+2+2: the beats are not 3:2:2 but about 43.7 : 27.3 : 29.0 (the second short beat is the shorter one),
      the first beat of every two-bar group is held 1.5 % longer, the tempo breathes and creeps up through a piece
      (compose.aksak holds that first beat in every metre)
  9/8 as 2+2+2+3: the long beat is held a touch short of 3:2 (real ratios 1.486 to 1.537), shares 2 : 2 : 2 : 2.95
  inside a beat the sixteenths are straight (players measure 0.98: no swing); each hand sits a few ms ahead of or behind
      the grid in its own way, and what is left is about 3.5 ms of scatter
  rolls: tapan switch 8 to 11 strokes a second, tarabuka finger rolls about 16.6
  ghost strokes about 9 dB under the main strokes (speed about 0.35 x); 15 to 20 dB between softest and hardest
"""
import numpy as np

from . import player
from .score import HAND_GAP, ALIASES_INST, ALIASES_STROKE, stroke_hand

SIXTEENTH = player.TATUM            # 88.2 ms: a sixteenth at 170 beats a minute, player.py's reference tempo
METRES = {
    # sixteenths per beat, and the beats' measured shares of the bar
    "7/8": dict(beats=(6, 4, 4), shares=tuple(player.SHARE)),
    "9/8": dict(beats=(4, 4, 4, 6), shares=(2.0, 2.0, 2.0, 2.95)),
    "2/4": dict(beats=(4, 4), shares=(1.0, 1.0)),
    "4/4": dict(beats=(4, 4, 4, 4), shares=(1.0, 1.0, 1.0, 1.0)),
}


def beat_starts(metre="7/8"):
    """index of the sixteenth each beat starts on, e.g. 7/8 -> [0, 6, 10], 9/8 -> [0, 4, 8, 12]"""
    out, k = [], 0
    for n in METRES[metre]["beats"]:
        out.append(k); k += n
    return out


def aksak(bars, metre="7/8", sixteenth=SIXTEENTH, start=0.05, accel=0.03, breath=0.006, seed=0):
    """time (s) of every sixteenth, bar by bar: a list of `bars` lists, plus one last list holding the time the last
    bar ends. For 7/8 at the default sixteenth this is player.timeline. In every metre: the beats at the metre's
    shares, the first beat of the first bar of each two-bar group held 1.5 % longer, a tempo that breathes (AR drift,
    sd `breath`) and creeps up by `accel` over the whole run. accel=0, breath=0 gives a strict grid apart from the
    held first beat."""
    m = METRES[metre]
    rng = np.random.default_rng(seed)
    share = np.array(m["shares"], float)
    if abs(share.sum() - 1.0) > 1e-9:
        share = share / share.sum()
    t = start; out = []; d = 0.0
    nsix = sum(m["beats"])
    for b in range(bars):
        d = 0.7 * d + rng.normal(0, breath)
        bar = nsix * sixteenth * (1 - accel * b / max(bars - 1, 1)) * (1 + d)
        sh = share * bar
        if b % 2 == 0:
            sh = sh * np.array([1.015] + [1.0] * (len(sh) - 1))
        tt = []
        for s, n in zip(sh, m["beats"]):
            tt += [float(t + i * s / n) for i in range(n)]
            t += s
        out.append(tt)
    out.append([float(t)])
    return out


def stroke(t, inst, name, v, **kw):
    """one stroke as a score entry"""
    e = dict(t=float(t), inst=inst, stroke=name, v=float(v))
    e.update(kw)
    return e


def roll(inst, n, rate=None, start=None, end=None, v=(2.0, 5.0), strokes=None):
    """n strokes at `rate` a second (tapan switch default 10, tarabuka 16.6), speed rising from v[0] to v[1]. Give
    `start` (first stroke) or `end` (the roll stops one stroke-gap before `end`, so it runs into a downbeat there).
    tarabuka alternates tek (right, th 0.4) and ka (left, th 2.6); tapan uses the switch. For the dajre use its own
    'roll' stroke (one entry: n, rate, cresc)."""
    inst = ALIASES_INST.get(inst, inst)
    rate = rate or (16.6 if inst == "darabuka" else 10.0)
    if start is None and end is None:
        raise ValueError("roll needs start= or end=")
    t0 = start if start is not None else end - n / rate
    out = []
    for i in range(n):
        w = v[0] + (v[1] - v[0]) * (i + 1) / n
        t = t0 + i / rate
        if inst == "darabuka":
            nm = (strokes or ("tek", "ka"))[i % 2]
            out.append(stroke(t, inst, nm, w, th=0.4 if nm == "tek" else 2.6))
        elif inst in ("tapan", "massive"):
            out.append(stroke(t, inst, (strokes or ("prachka",))[i % len(strokes or ("prachka",))], w))
        else:
            raise ValueError("the dajre has its own roll stroke: {'stroke': 'roll', 'n': 8, 'rate': 16.6}")
    return out


# where each stroke sits against the grid (player.py: the beater lands a touch late, the switch a touch early, ...)
LATE = dict(kukuda=0.004, kukuda_dead=0.004, prachka=-0.003, prachka_tip=0.002, prachka_buzz=-0.003,
            doum=0.0, tek=0.003, ka=0.004, slap=0.002, ghost=0.003, dum=0.0, tak=0.003, jingle=0.003, roll=0.0, shake=0.0)


def feel(strokes, seed=0, scatter=0.0035, speed_sd=0.07):
    """the player's own timing and touch (player.Take.add): each stroke placed `LATE` off the grid for its hand, plus
    `scatter` s of human scatter and a lognormal `speed_sd` on its speed. The drum's own hit-to-hit variation (hand,
    stick, spot) is separate: the score's `variation`. Speeds are kept inside the playable range."""
    from .score import VOCAB
    r = np.random.default_rng(seed)
    out = []
    for e in sorted(strokes, key=lambda e: e["t"]):
        e = dict(e)
        inst = ALIASES_INST.get(e["inst"], e["inst"])
        nm = ALIASES_STROKE.get(inst, {}).get(e["stroke"], e["stroke"])
        e["t"] = float(max(0.0, e["t"] + LATE.get(nm, 0.0) + r.normal(0, scatter)))
        lo, hi = VOCAB[inst][nm][0]
        e["v"] = float(np.clip(e["v"] * np.exp(r.normal(0, speed_sd)), lo, hi))
        out.append(e)
    return out


def two_hands(strokes):
    """player.one_hand_at_a_time for score entries: a hand cannot land again inside its recovery time (tapan beater
    140 ms, switch 50 ms; tarabuka and dajre bass hand 100 ms, fingers 45 ms; a tarabuka finger stroke less than 30 ms
    after the bass hand is taken by it, while the two hands landing at the same instant is fine). Of two strokes of one
    hand too close, the harder one stays; a finger stroke taken by the bass hand is dropped. The same rule as
    score.hand_clashes, so a list that has been through here passes the validator."""
    def hand(e):
        inst = ALIASES_INST.get(e["inst"], e["inst"])
        return inst, stroke_hand(inst, ALIASES_STROKE.get(inst, {}).get(e["stroke"], e["stroke"]))

    def busy(e):
        return (e.get("n", 14) - 1) / e.get("rate", 16.6) if e["stroke"] == "roll" else 0.0

    out = []
    for e in sorted(strokes, key=lambda e: e["t"]):
        h = hand(e)
        gap = HAND_GAP[h[1]]
        clash = [o for o in out[-16:] if hand(o) == h and gap > 0 and e["t"] - o["t"] < gap + busy(o)]
        if h[1] == "fingers" and h[0] == "darabuka":
            clash += [o for o in out[-16:] if hand(o) == (h[0], "low") and 1e-9 < e["t"] - o["t"] < 0.03]
        if clash:
            o = clash[-1]
            if e["v"] > o["v"] and hand(o) == h:
                out.remove(o); out.append(e)
            continue
        out.append(e)
    return out


def score(strokes, seed=13, variation=1.0, **top):
    """wrap strokes into a score dict (top: duration, tail, mix, title, notes)"""
    s = dict(seed=int(seed), variation=float(variation), strokes=sorted(strokes, key=lambda e: e["t"]))
    s.update(top)
    return s
