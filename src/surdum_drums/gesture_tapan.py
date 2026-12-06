"""gesture_tapan.py: what a player's hands, sticks, drum and microphone do differently from stroke to stroke.

    draw(events, seed, amount=1.0) -> events

Takes the stroke list the player writes (dicts with t, inst, st, v, j ...) and returns a copy where every tapan stroke
carries extra keys that chain.play / kit read (a missing key means 'as before'). Nothing here touches the sound: every
key is a cause, in units a real hand or stick has.

  beater (kukuda*):  r, th     where the knob lands (r / skin radius, angle rad), round an aim point that drifts
                     v_mul     how fast, on top of the written speed (the arm's drift through a phrase)
                     lift_mul  grip: how soon the hand takes the beater back (x kukuda.lift; < 1 half-buried, > 1 open)
                     rc_mul    which part of the round knob meets the skin (x contact radius kukuda.rc): beater angle
  thin stick (prachka*): r0, th  where its tip lands, round a drifting aim point
                     tilt      tip first (> 0) or flatter / shaft first (<= 0), rad
                     reach     how much of its length (m) can touch the skin
                     v_mul     as for the beater
  the drum on its strap: mic_db = [bass-side mic, thin-stick-side mic] dB: the drum swings (both mics nearer or
                     further) and turns (one skin nearer, the other further) on the player's shoulder, a slow pendulum

Three time scales for each cause: `fix` (one value per take: this hand, this day), `drift` (AR(1) from stroke to stroke
of the same hand: x = rho x + sqrt(1 - rho^2) sd e) and `hit` (independent per stroke). amount scales every deviation
(0 = the events unchanged, bit for bit). Spots: at amount 1 the clustered draw replaces the player's uniform j
spot; in between the two are blended.

The amounts are set from measurements of real solos: strokes cut from twelve tapan solos, with one
player's studio solo as the target.
"""
import copy
import numpy as np

# sd per time scale; rho = stroke-to-stroke correlation of the drift. Spots in units of r/a and rad.
G = dict(
    # beater: the target player's beater strokes have no stroke-to-stroke memory (lag-1 of every feature -0.14..+0.18), so the
    # beater is mostly per-hit. Spot clustered: its radius moves 250 Hz-2 kHz at 10-60 ms, which the model already has.
    beater=dict(r=dict(aim=0.10, fix=0.008, drift=0.006, rho=0.2, hit=0.013, lo=0.05, hi=0.16),
                th=dict(aim=0.0, fix=0.25, drift=0.15, rho=0.2, hit=0.30, lo=-np.pi, hi=np.pi),
                v=dict(fix=0.03, drift=0.03, rho=0.2, hit=0.08, lo=0.75, hi=1.3),           # log units
                lift=dict(fix=0.05, drift=0.05, rho=0.2, hit=0.24, lo=0.95, hi=1.45),        # log units: the grip. lo 0.9: a hard
                #   stroke still holds its note 5.5 dB under its top (0.72 gave 7.3, the target is 2-5; 1.0 gives 4.8)
                rc=dict(fix=0.0, drift=0.0, rho=0.0, hit=0.12, lo=0.78, hi=1.3)),           # log units
    # thin stick: its strokes carry memory (lag-1 of level 0.40, boom 0.49, knock 0.46): mostly drift. Spot clustered
    # (the player's uniform j already over-fills 250 Hz-2 kHz after 10 ms); tilt and reach move the first 10 ms.
    stick=dict(r0=dict(aim=0.05, fix=0.005, drift=0.010, rho=0.7, hit=0.010, lo=0.0, hi=0.12),
               th=dict(aim=1.2, fix=0.05, drift=0.10, rho=0.7, hit=0.08, lo=-np.pi, hi=np.pi),
               tilt=dict(aim=0.01, fix=0.002, drift=0.008, rho=0.7, hit=0.010, lo=-0.012, hi=0.04),
               reach=dict(aim=0.18, fix=0.005, drift=0.012, rho=0.7, hit=0.016, lo=0.12, hi=0.23),
               v=dict(fix=0.03, drift=0.12, rho=0.7, hit=0.06, lo=0.6, hi=1.5)),
    sway=dict(swing=0.04, turn=0.04, rho=0.85, R=0.4))                                      # metres; per tapan stroke


class _Cause:
    def __init__(self, c, rng):
        self.c = c; self.r = rng
        self.fix = rng.normal(0, c["fix"]) if c.get("fix") else 0.0
        self.d = rng.normal(0, c["drift"]) if c.get("drift") else 0.0

    def next(self):
        c = self.c
        if c.get("drift"):
            self.d = c["rho"] * self.d + np.sqrt(1 - c["rho"] ** 2) * self.r.normal(0, c["drift"])
        return self.fix + self.d + (self.r.normal(0, c["hit"]) if c.get("hit") else 0.0)


def draw(events, seed, amount=1.0, g=None):
    ev = copy.deepcopy(events)
    if amount == 0:
        return ev
    g = G if g is None else g
    r = np.random.default_rng(seed)
    b = {k: _Cause(c, r) for k, c in g["beater"].items()}
    s = {k: _Cause(c, r) for k, c in g["stick"].items()}
    sw = g["sway"]; xs = r.normal(0, sw["swing"]); xt = r.normal(0, sw["turn"])
    r0_today = None
    from . import kit
    r0_today = kit.P["tapan"]["prachka"]["r0"]
    A = float(amount)
    clip = lambda x, c: float(np.clip(x, c["lo"], c["hi"]))
    for e in sorted([e for e in ev if e["inst"] == "tapan"], key=lambda e: e["t"]):
        j = e.get("j", 0.0)
        # the drum on its strap: a slow pendulum, moved a little by every stroke
        k_ = sw["rho"]; q = np.sqrt(1 - k_ ** 2)
        xs = k_ * xs + q * r.normal(0, sw["swing"]); xt = k_ * xt + q * r.normal(0, sw["turn"])
        d0, d1 = A * (xs + xt), A * (xs - xt)
        e["mic_db"] = [float(20 * np.log10(sw["R"] / (sw["R"] + d0))), float(20 * np.log10(sw["R"] / (sw["R"] + d1)))]
        if e["st"].startswith("kukuda"):
            c = g["beater"]
            r_new = clip(c["r"]["aim"] + b["r"].next(), c["r"]); th_new = c["th"]["aim"] + b["th"].next()
            r_old, th_old = 0.07 + 0.06 * abs(j), 1.5 * j
            e["r"] = float(r_old + A * (r_new - r_old)); e["th"] = float(th_old + A * (th_new - th_old))
            e["v_mul"] = float(np.exp(A * np.log(clip(np.exp(b["v"].next()), c["v"]))))
            e["lift_mul"] = float(np.exp(A * np.log(clip(np.exp(b["lift"].next()), c["lift"]))))
            e["rc_mul"] = float(np.exp(A * np.log(clip(np.exp(b["rc"].next()), c["rc"]))))
        elif e["st"].startswith("prachka"):
            c = g["stick"]
            r_new = clip(c["r0"]["aim"] + s["r0"].next(), c["r0"]); th_new = c["th"]["aim"] + s["th"].next()
            r_old, th_old = r0_today + 0.05 * j, 1.2 + 0.25 * j
            e["r0"] = float(r_old + A * (r_new - r_old)); e["th"] = float(th_old + A * (th_new - th_old))
            if e["st"] != "prachka_tip":            # the tip tap is played on the tip on purpose (its own tilt)
                e["tilt"] = float(c["tilt"]["aim"] + A * (clip(c["tilt"]["aim"] + s["tilt"].next(), c["tilt"]) - c["tilt"]["aim"]))
            else:
                s["tilt"].next()
            e["reach"] = float(c["reach"]["aim"] + A * (clip(c["reach"]["aim"] + s["reach"].next(), c["reach"]) - c["reach"]["aim"]))
            e["v_mul"] = float(np.exp(A * np.log(clip(np.exp(s["v"].next()), c["v"]))))
    return ev


def mic_curve(events, n, fs=48000):
    """the two mic gains over time (linear), from the drum's position at each stroke, joined smoothly (a pendulum does
    not jump). None if no stroke carries mic_db."""
    pts = sorted([(e["t"], e["mic_db"]) for e in events if e.get("mic_db") is not None and e["inst"] == "tapan"])
    if not pts:
        return None
    t = np.array([p[0] for p in pts]); g = np.array([p[1] for p in pts])
    tt = np.arange(n) / fs
    out = np.stack([np.interp(tt, t, g[:, i]) for i in range(2)])
    from scipy.ndimage import uniform_filter1d
    out = uniform_filter1d(out, int(0.08 * fs), axis=1, mode="nearest")
    return 10 ** (out / 20)

# grip floor raised 0.9 -> 0.95, so a hard stroke's note stays inside the target 2-5 dB hold (0.9 gave 5.5, 1.0 gives 4.8).
