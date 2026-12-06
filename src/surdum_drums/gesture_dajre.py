"""gesture_dajre: what makes a real def stroke different from the last one, drawn as CAUSES, never as sound.

    import gesture_dajre
    events = gesture_dajre.draw(events, seed, amount=1.0)      # then dajre2.render(events, ...)

amount 0 = exactly the output without variation (every key is drawn but every deviation is multiplied by 0, so the
render takes the new code path with neutral values); 1 = the spread fitted to a real player's def. Same seed, same take.

Every key is something a hand, the frame or the microphone does (dajre2 reads them; a missing key = as before):

  key        what it is                                                    time scale
  v          stroke speed (the existing key, scaled)                       drift + per hit
  g_dr       where the fingers land, radius offset (share of the radius)   drift (aim point per stroke kind) + per hit
  g_dth      where the fingers land, angle offset (rad)                    drift + per hit
  g_F1       finger stiffness (tense or relaxed hand), x F1                drift + per hit
  g_lam      fingertip loss, x lam                                         per hit
  g_mass     how much of the arm follows the finger, x mass                per hit
  g_gap      how far apart in time the fingers land, x gap_ms             per hit
  g_jr       jingle stroke: how far in from the edge the finger's side
             lands on the skin (share of the radius)                       per hit
  g_js       jingle stroke: how much of the finger's speed the skin gets   per hit
  g_ztilt    the frame's tilt at this stroke, per zil pair (deg, offset
             from the instrument's tilt_deg): the
             frame is held in the air and turns with the playing; each
             pin sits at its own angle in its slot                         fixed per pair + drift
  g_dist     the frame's distance to the microphone, offset (m)           drift
  g_push     the holding hand meeting the stroke (m/s of the frame)        per hit
  g_jhit     jingle stroke: how squarely the finger catches the disc, x
             the share of the finger's momentum the disc takes             per hit

Measurements behind the amounts: a real player's def strokes. The lag-1 correlation of stroke
features between neighbouring strokes of one kind is ~0 within a take (-0.2..-0.4 after removing the take's mean,
= what independent draws give with 3-6 strokes a take) and 20-35 % of the variance lies between takes: so most of the
spread is per hit, and the shared part moves slowly (a take, many seconds), not stroke to stroke.
"""
import copy
import numpy as np

# amounts at amount = 1 (fitted to those measurements). Hand amounts per stroke kind: sd of the per-hit part (lognormal
# for multipliers), and of the slow part (drift) where there is one.
HAND = dict(
    # dum: the spread of the time between the fingers landing (gap) moves every region of the picture together
    # (corr +0.5..+0.7 with each region's level in a phrase), like the real dum's first principal axis
    # (25 %: everything over the note up or down together); at 0.25 the dum's spread was 1.31 x the real one
    dum=dict(v=0.06, v_dr=0.04, r=0.02, r_dr=0.015, th=0.08, th_dr=0.08, F1=0.08, F1_dr=0.04, lam=0.08, mass=0.05, gap=0.12),
    # the tak is the stroke that jumps ~15 dB above a certain momentum on the edge (measured: v 3.6-3.95 m/s with
    # 1.2-1.3 x the finger's mass gave +14..+18 dB): only speed, spot and angle vary, and the speed never goes over
    # the written speed or 4.2 m/s, whichever is higher
    tak=dict(v=0.05, v_dr=0.03, r=0.004, r_dr=0.003, th=0.10, th_dr=0.12, F1=0.0, F1_dr=0.0, lam=0.0, mass=0.0, gap=0.0, vmax=4.2),
    slap=dict(v=0.10, v_dr=0.05, r=0.08, r_dr=0.05, th=0.20, th_dr=0.15, F1=0.25, F1_dr=0.10, lam=0.12, mass=0.15, gap=0.50),
    jingle=dict(v=0.05, v_dr=0.04, r=0.0, r_dr=0.0, th=0.08, th_dr=0.0, F1=0.0, F1_dr=0.0, lam=0.0, mass=0.0, gap=0.0),
)
A = dict(
    jr=0.08, js=0.30,                           # jingle: |N(0, jr)| in from the edge; lognormal sd of the skin's share
    jhit=0.30, jhit_max=0.3,                    # jingle: lognormal sd of how squarely the finger catches the disc; it
                                                # can never hand the disc more than +60 % of its usual share (0.3 ->
                                                # 0.48 of the finger's momentum): an uncapped 3-sd draw gave 1.13 of
                                                # it, a stroke 12 dB over the rest
    tilt_drift=6.0, tilt_pair=3.0,              # deg
    dist_drift=0.04,                            # m
    push=dict(dum=0.0, tak=0.0, slap=0.10, jingle=0.0),  # m/s, per hit (|N|)
    tau=4.0,                                    # s, the drift's time constant
)
KIND = dict(dum="dum", tak="tak", slap="slap", jingle="jingle")
NPAIRS = 5


def _ar(rng, ts, tau, sd):
    """slow drift: d <- rho d + sqrt(1 - rho^2) sd noise, rho = exp(-dt / tau), sampled at the stroke times"""
    out = np.zeros(len(ts)); d = rng.normal(0, sd); last = None
    for i, t in enumerate(ts):
        if last is not None:
            rho = np.exp(-max(t - last, 0.0) / tau)
            d = rho * d + np.sqrt(1 - rho * rho) * rng.normal(0, sd)
        out[i] = d; last = t
    return out


def draw(events, seed, amount=1.0, amounts=None, hand=None):
    a = dict(A); a.update(amounts or {})
    H = {c: dict(HAND[c], **((hand or {}).get(c, {}))) for c in HAND}
    push = a["push"] if isinstance(a["push"], dict) else {c: a["push"] for c in HAND}
    k = float(amount)
    ev = copy.deepcopy(events)
    idx = [i for i, e in enumerate(ev) if e.get("st") in KIND]
    idx.sort(key=lambda i: ev[i]["t"])
    ts = np.array([ev[i]["t"] for i in idx])
    rng = np.random.default_rng(int(seed) * 7919 + 17)
    # drifts, unit sd, one process per quantity over the whole take (the aim point one per stroke kind)
    dv = _ar(rng, ts, a["tau"], 1.0)
    dF = _ar(rng, ts, a["tau"], 1.0)
    dth = {c: _ar(rng, ts, a["tau"], 1.0) for c in KIND}
    dr = {c: _ar(rng, ts, a["tau"], 1.0) for c in KIND}
    tilt = _ar(rng, ts, a["tau"], a["tilt_drift"])
    dist = _ar(rng, ts, a["tau"], a["dist_drift"])
    pair_off = rng.normal(0, a["tilt_pair"], NPAIRS)          # fixed: no two pins sit alike
    for n, i in enumerate(idx):
        e = ev[i]; c = KIND[e["st"]]; h = H[c]
        # per-hit draws (all drawn every time, so the stream does not depend on the stroke kind)
        z = rng.normal(0, 1, 11)
        v0 = e.get("v", 3.0)
        v = v0 * np.exp(k * (h["v_dr"] * dv[n] + h["v"] * z[0]))
        if "vmax" in h:
            v = min(v, max(v0, h["vmax"]))
        e["v"] = float(v)
        e["g_dr"] = float(k * (h["r_dr"] * dr[c][n] + h["r"] * z[1]))
        e["g_dth"] = float(k * (h["th_dr"] * dth[c][n] + h["th"] * z[2]))
        e["g_F1"] = float(np.exp(k * (h["F1_dr"] * dF[n] + h["F1"] * z[3])))
        e["g_lam"] = float(np.exp(k * h["lam"] * z[4]))
        e["g_mass"] = float(np.exp(k * h["mass"] * z[5]))
        e["g_gap"] = float(np.clip(np.exp(k * h["gap"] * z[6]), 0.4, 2.5))   # clipped: an unclipped draw reached x3.95 and gave a slap 8 dB under the rest
        e["g_jr"] = float(k * a["jr"] * abs(z[7]))
        e["g_js"] = float(np.clip(np.exp(k * a["js"] * z[8]), 0.6, 1.4))   # a 1.99 draw made a jingle 4 dB over the rest with a 0.98 sample step
        e["g_push"] = float(k * push.get(c, 0.0) * abs(z[9]))
        e["g_ztilt"] = [float(k * (tilt[n] + pair_off[q])) for q in range(NPAIRS)]
        e["g_dist"] = float(k * dist[n])
        e["g_jhit"] = float(min(np.exp(k * a["jhit"] * z[10]), 1.0 + k * a["jhit_max"]))
    return ev

# jhit_max 0.6 -> 0.3 and g_js clipped to 0.6..1.4. A jingle drawn at a cap of x1.6 stood 2.5 dB over the loudest
# jingle played without variation and made the file's largest sample step; the zils are where sharp, click-like
# peaks come from.
