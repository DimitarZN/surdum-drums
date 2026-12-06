"""gesture_dar: what makes one real tarabuka stroke differ from the next, drawn as CAUSES (the hand, where it lands, the
drum turning on the lap), never as changes to the sound.

    events = gesture_dar.draw(events, seed, amount=1.0)

takes the player's stroke list (dicts with t, inst, st, v, th ...) and returns a new list in which every tarabuka stroke
carries its own hand (keys g_*; chain.play / kit read them, a missing key means "as before"):

    g_v      speed factor on the written v (how fast this hand comes down)
    g_dr     landing radius moved by this much (share of the skin radius; + = toward the rim)
    g_dth    landing angle moved (rad); part of it is the drum turning on the lap, shared by every stroke
    g_mass   effective mass factor (how much hand / arm is behind the finger)
    g_F1     fingertip stiffness factor (tense or loose finger, pad or tip)
    g_lam    fingertip loss factor
    g_rc     contact size factor
    g_hold, g_hold_s   (slap) how hard / how long the fingers stay on the skin
    g_heel, g_heel_s, g_heel_dt   (slap) how much heel and arm comes down, how long it stays, how late after the fingers
    g_gap_ms (doum, slap) the spread of the fingers in time

Every cause has three parts (a hand is not a machine with jitter): a FIXED part per hand (right hand: doum, tek, slap,
right-hand ghosts; left hand: ka, left-hand ghosts), a slow DRIFT over the phrase (AR(1) from stroke to stroke of that
hand, d = rho d + sqrt(1 - rho^2) n), and an independent per-hit remainder. Shares and the size of each cause at
amount 1 are in CAUSES; they were set by matching the spread of a real player's own phrases, cut from the
recordings and from the model the same way. amount 0 returns the events unchanged.
Draws are clipped at 2.5 sd so no hit is outside what a hand does.
"""
import copy
import numpy as np

RIGHT, LEFT = 0, 1

# cause: (log? , sd at amount 1 per class, (fixed share, drift share), drift rho)
# log causes are multipliers exp(x); linear causes are added. sd per class: doum, tek (also ka, ghost), slap.
CAUSES = {
    "g_v":       dict(log=True,  sd=dict(doum=0.10, tek=0.08, slap=0.10), share=(0.05, 0.05), rho=0.7),
    "g_dr":      dict(log=False, sd=dict(doum=0.03, tek=0.015, slap=0.06), share=(0.15, 0.05), rho=0.7),
    "g_dth":     dict(log=False, sd=dict(doum=0.15, tek=0.15, slap=0.15), share=(0.15, 0.05), rho=0.7),
    "g_mass":    dict(log=True,  sd=dict(doum=0.25, tek=0.15, slap=0.25), share=(0.15, 0.05), rho=0.7),
    "g_F1":      dict(log=True,  sd=dict(doum=0.30, tek=0.12, slap=0.30), share=(0.15, 0.05), rho=0.7),
    "g_lam":     dict(log=True,  sd=dict(doum=0.10, tek=0.10, slap=0.10), share=(0.15, 0.05), rho=0.7),
    "g_rc":      dict(log=True,  sd=dict(doum=0.15, tek=0.10, slap=0.12), share=(0.15, 0.05), rho=0.7),
    "g_gap_ms":  dict(log=True,  sd=dict(doum=0.30, slap=0.40), share=(0.1, 0.05), rho=0.7),
    "g_hold":    dict(log=True,  sd=dict(slap=0.35), share=(0.1, 0.05), rho=0.7),
    "g_hold_s":  dict(log=True,  sd=dict(slap=0.25), share=(0.1, 0.05), rho=0.7),
    "g_heel":    dict(log=True,  sd=dict(slap=0.35), share=(0.1, 0.05), rho=0.7),
    "g_heel_s":  dict(log=True,  sd=dict(slap=0.30), share=(0.1, 0.05), rho=0.7),
    "g_heel_dt": dict(log=True,  sd=dict(slap=0.30), share=(0.1, 0.05), rho=0.7),
}
TURN = dict(sd=0.05, rho=0.97)       # the drum turning on the lap against the mic (rad, slow, shared by every stroke)
CLIP = 2.5


def _cls(st):
    return {"doum": "doum", "tek": "tek", "ka": "tek", "ghost": "tek", "slap": "slap"}.get(st)


def _hand(e):
    if e["st"] == "ka":
        return LEFT
    if e["st"] == "ghost":
        return LEFT if np.cos(e.get("th", 0.4) - 2.6) > 0 else RIGHT
    return RIGHT


def draw(events, seed, amount=1.0, causes=None):
    """events: the player's stroke dicts. Returns a new list (same order) with g_* keys on tarabuka strokes."""
    out = copy.deepcopy(list(events))
    if amount <= 0:
        return out
    C = causes or CAUSES
    r = np.random.default_rng(seed)
    z = lambda: float(np.clip(r.normal(), -CLIP, CLIP))
    fixed = {(c, h, k): z() for c in sorted(C) for h in (RIGHT, LEFT) for k in ("doum", "tek", "slap")}
    drift = {}
    turn = 0.0
    tprev = None
    order = sorted(range(len(out)), key=lambda i: out[i]["t"])
    for i in order:
        e = out[i]
        if e.get("inst") != "darabuka" or _cls(e["st"]) is None:
            continue
        k = _cls(e["st"]); h = _hand(e)
        # the drum turns slowly on the lap: AR(1) per second of playing
        dtp = 0.0 if tprev is None else max(e["t"] - tprev, 0.0); tprev = e["t"]
        a = TURN["rho"] ** dtp
        turn = a * turn + np.sqrt(1 - a * a) * z()
        for c, p in C.items():
            sd = p["sd"].get(k)
            if not sd:
                continue
            fs_, ds_ = p["share"]
            key = (c, h, k)
            d = drift.get(key, z())
            d = p["rho"] * d + np.sqrt(1 - p["rho"] ** 2) * z(); drift[key] = d
            x = amount * sd * (np.sqrt(fs_) * fixed[key] + np.sqrt(ds_) * d + np.sqrt(max(1 - fs_ - ds_, 0.0)) * z())
            if c == "g_dth":
                x += amount * TURN["sd"] * turn
            e[c] = float(np.exp(x)) if p["log"] else float(x)
    return out

# doum finger spread 0.50 -> 0.30 (its 95th percentile was a doum +6.2 dB with a 19.4 dB spike, real p90 15.2). speed
# spread 0.20 / 0.15 / 0.20 -> 0.10 / 0.08 / 0.10. Fitted at the larger values it supplied ALL of the player's level spread
# on phrases written at one speed per class; in a score the dynamics are written, and the doum's level grows faster than
# its speed (four doums written alike came out 9.5 dB apart, slaps 8.8 dB). Motor noise only, like the tapan (0.08) and
# def (0.05-0.10).
