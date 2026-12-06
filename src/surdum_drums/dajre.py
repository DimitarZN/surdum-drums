"""Dajre / def / daire: a frame drum with jingles, physically modelled. No samples, no noise generators.

Objects
  skin     one circular head (drum.make_head, rough=0.025) on a shallow frame that is OPEN at the back: built with the
           engine's Drum, one head, a huge volume (no air spring), no port, no cavity. Air loads both faces (wet_sides=2).
  hand     the engine's lumped Hunt-Crossley strikers (finger pads, flat fingers, palm with a hold force).
  frame    a rigid wooden ring of mass M held by one hand at the bottom of the rim: translation z along the drum axis plus
           two rocking angles, a spring-damper at the hand point and a torsional (wrist) spring-damper. It is pushed by
           the skin's pull on the rim (worked out from the engine, see _rim_force), by a finger hitting the rim
           directly (its own Hunt-Crossley contact, integrated here) and, for the shake, by the hand moving.
  zils     `pairs` pairs of domed brass discs on pins in slots, free to slide along the pin (the drum axis) between the
           slot's two walls. 1-D bouncing simulation per disc in the frame's moving reference (pseudo-force from the
           frame's acceleration at that pair's place on the rim, gravity along the tilted axis, pin friction).
           Collisions disc-disc and disc-wall use restitution; every collision, with its own impact speed and Hertz
           contact time, kicks that disc's modes (free-edge thin plate frequencies raised by the dome, shallow-shell
           formula; each disc slightly different). Two discs resting on each other, or a disc resting on the wood,
           damp each other's modes.
  mic      the skin through the engine's far-field mic (0.4 m); each disc radiates its modal acceleration with an
           efficiency factor eta (the one level number for the zils) and the delay of its own distance.

Strokes (all take time t, speed v m/s, position r (fraction of radius) and th (rad), jitter j in -1..1):
  dum, tak, slap, jingle_tap, shake, roll.  Instrument: dajre(size=0.28, tune=298.5, pairs=5, ...).
Events for render(): dicts {'t': s, 'st': 'dum'|'tak'|'slap'|'jingle'|'shake'|'roll', 'v': m/s, 'j': -1..1, ...}.

Each number below says where it comes from: measured on real def strokes, or a physics estimate.
"""
import numpy as np
import numba as nb
from .drum import Drum, make_head, lumped, RHO, C

FS = 48000

# ------------------------------------------------------------------------------------------------ the numbers
P = dict(
    # skin. f01 and f11 measured on the real def (dum 30 ms partials: 296-299 Hz, 534-540 Hz); with both faces in air
    # (wet_sides=2) the ratio f11/f01 = 1.80 fixes sigma = 0.102 kg/m2 for a 28 cm head.
    size=0.28, tune=298.5, sigma=0.102, wet=2, Eh=3.0e4, rough=0.025, split=0.006,
    # decay, measured on the real strokes: T60 of the 299 Hz partial 0.484 s (dum median), of the 537 Hz partial
    # 0.74 s (dum median), 2 kHz octave ring 0.35 s (dum median). The material loss is the straight line through the
    # last two; the radiation term of the axisymmetric modes is scaled so the (0,1) mode lands on 0.484 s.
    t60_01=0.484, t60_11=0.74, t60_2k=0.35, ftop=12000.0,
    mic_deg=25.0, mic_phi=0.6, mic_R=0.4,
    # frame (physics estimates). Held at the bottom of the rim by one hand: a hand mass on a grip spring (damping ratio
    # 0.4; hand-arm vibration models put the hand's lumped masses at 0.1-0.5 kg and palm/finger stiffness at
    # 1e3-1e5 N/m), the arm holding the hand at 4 Hz, the wrist against rocking (damping ratio 0.5). Axis tilted 20 deg
    # from horizontal (head up). Chosen: a firm grip (thumb through the hole, frame in the web of the hand) 3e5 N/m,
    # hand 0.5 kg, wrist 40 Hz.
    # Softer/stiffer grips (2e4..1e6 N/m, 0.4..1.5 kg) were tried: the dum's zil impacts stay 1.1-1.9 m/s.
    # Frame mass revised to 0.45 kg: a def frame is 10-12 mm hardwood (0.94 m x 0.06 m x 0.011 m x 700 kg/m3 = 0.43 kg).
    depth=0.055, frame_mass=0.45, hand_mass=0.5, grip_k=3.0e5, grip_zeta=0.4, arm_f=4.0, wrist_f=40.0, hand_zeta=0.5,
    hand_th=-np.pi / 2, tilt_deg=20.0,
    # zils: brass E 105 GPa, 8500 kg/m3, nu 0.33. The zil peaks measured on the real def fix h/b^2 and H/b^2 only
    # (the fit to them: h 0.73 mm, dome 2.4 mm at b = 25 mm); at 43 mm across that is 0.54 mm thick, 1.78 mm dome.
    # Spread between discs 3 %; stack height of a domed disc 2 mm and free play of a pair on its pin 4 mm (estimates)
    pairs=5, zb=0.0215, zh=0.54e-3, zH=1.78e-3, zspread=0.03, zstack=2.0e-3, zplay=4.0e-3,
    e_pair=0.55, e_wall=0.35, mu_pin=0.3,
    # zil ring: free T60 at 3 kHz and its fall with frequency; touching T60 (pair resting together / disc on wood)
    zt60=0.30, zt60_exp=0.5, zt60_touch=0.025, zt60_wall=0.05,
    # radiation efficiency of a disc (fraction of its area moving as one piston): the single zil level number, set so the
    # model's jingle tap has the real jingle strokes' zil share (-3.2 dB above 3 kHz in 0-150 ms); 0.05 gave -0.7 dB
    # (0.02 gave -1.5 dB with the final frame; Z/S scaled to -3.2 dB gives 0.012)
    zeta_rad=0.012,
    # strokes: hand numbers from the tarabuka's fitted hands (same hands, same physics), placed for a def
    dum=dict(mass=0.03836, K=7.5878e6, alpha=1.8, lam=0.33182, rc=0.010178, r=0.42),
    # tak: one fingertip (2.5 g) right at the hoop (r 0.96, where the skin is stiff enough to throw the finger back in
    # under a millisecond; further in, the 299 Hz note swamps the stroke) and 0.4 of the blow on the wood. Set from the
    # 9 real taks: partials 300-1050 Hz within 6 dB of each other, zil share -16 dB.
    tak=dict(mass=0.0025, K=3.2914e7, alpha=1.6, lam=0.23092, rc=0.006, r=0.96, rim=0.4),
    slap=dict(mass=0.0030534, K=5.415e6, alpha=1.8, lam=3.5776, rc=0.016867, hold=11.757, hold_s=0.088379, r=0.62),
)

BRASS = dict(E=1.05e11, rho=8500.0, nu=0.33)
# free-edge circular plate, nu ~ 0.33 (Leissa, Vibration of Plates, table 2.3): lambda^2 = omega a^2 sqrt(rho h / D),
# (nodal diameters, nodal circles); 'ax' marks the axisymmetric ones, which feel the dome fully
PLATE = [(5.253, 2, 0), (9.084, 0, 1), (12.23, 3, 0), (20.52, 1, 1), (21.6, 4, 0), (33.1, 5, 0), (35.25, 2, 1),
         (38.55, 0, 2), (46.9, 6, 0), (52.9, 3, 1), (63.0, 7, 0), (73.1, 4, 1), (81.6, 8, 0), (84.6, 0, 3)]


# ------------------------------------------------------------------------------------------------ instrument
class Dajre:
    def __init__(self, size=None, tune=None, pairs=None, seed=7, os=4, **kw):
        p = dict(P); p.update({k: v for k, v in kw.items() if v is not None})
        if size is not None: p["size"] = size
        if tune is not None: p["tune"] = tune
        if pairs is not None: p["pairs"] = int(pairs)
        self.p = p; self.seed = seed; self.os = os
        a = p["size"] / 2; self.a = a
        self.skin = self._head(a, p["ftop"], seed)
        self.probe = self._head(a, 4000.0, seed)          # same skin, fewer modes: only used to read the rim force
        self.zils = self._zils()
        self.skin_events = []; self.frame_events = []

    def _head(self, a, ftop, seed):
        p = self.p
        sig, wet = p["sigma"], p["wet"]
        f01v = p["tune"] * np.sqrt((sig + wet * RHO * a / 2.404826) / sig)
        # material loss: straight line in decay rate through (f11, t60_11) and (2 kHz, t60_2k)
        f11 = p["tune"] * 1.80
        s11, s2k = 6.91 / p["t60_11"], 6.91 / p["t60_2k"]
        slope = (s2k - s11) / (2000.0 - f11)
        s0 = s11 - slope * f11
        h = make_head(a, sigma=sig, f01_vac=f01v, Eh=p["Eh"], jmax=2.405 * ftop / p["tune"], t60_lo=6.91 / s0,
                      t60_hi=p["t60_2k"], f_hi=2000.0, seed=seed, wet_sides=wet, split=p["split"], rough=p["rough"])
        rad = h["damp"] - h["damp_mat"]
        k01 = int(np.argmin(np.where(h["m"] == 0, h["j"], 99)))
        need = 6.91 / p["t60_01"] - h["damp_mat"][k01]
        h["kappa_rad"] = kap = max(need, 0.0) / rad[k01]
        h["damp"] = h["damp_mat"] + kap * rad          # open back: the monopole loss of the engine is too much; scaled
        return h

    def _zils(self):
        p = self.p; rng = np.random.default_rng(self.seed + 50)
        n = 2 * p["pairs"]
        E, rho, nu = BRASS["E"], BRASS["rho"], BRASS["nu"]
        f = np.zeros((n, len(PLATE))); ax = np.array([m == 0 for _, m, _ in PLATE])
        lam2 = np.array([l for l, _, _ in PLATE])
        for i in range(n):
            h = p["zh"] * (1 + rng.normal(0, p["zspread"])); H = p["zH"] * (1 + rng.normal(0, 3 * p["zspread"]))
            b = p["zb"] * (1 + rng.normal(0, p["zspread"] / 3))
            fp = lam2 / (2 * np.pi * b * b) * np.sqrt(E * h * h / (12 * (1 - nu ** 2) * rho))
            R = b * b / (2 * H)                                     # radius of the dome
            fR = np.sqrt(E / rho) / (2 * np.pi * R)                 # its ring frequency
            # shallow spherical shell (Soedel): omega^2 = omega_plate^2 + E/(rho R^2) for modes that stretch the
            # middle surface; modes with nodal diameters can bend round the dome and feel it much less (1/(1+n^2))
            nd = np.array([d for _, d, _ in PLATE])
            f[i] = np.sqrt(fp ** 2 + fR ** 2 / (1 + nd ** 2))
        keep = f.max(0) < 16000.0
        f = f[:, keep]
        m_disc = rho * np.pi * p["zb"] ** 2 * p["zh"]
        s_free = 6.91 / (p["zt60"] * (f / 3000.0) ** (-p["zt60_exp"]))
        # where each disc is hit on each mode (mode shape at the contact): rim contact for disc on disc, near the hole
        # for disc on wood (the slot ends), fixed random signs and sizes per disc and mode
        sh_pair = rng.uniform(0.4, 1.0, f.shape) * rng.choice([-1, 1], f.shape)
        sh_wall = rng.uniform(0.2, 0.8, f.shape) * rng.choice([-1, 1], f.shape)
        th = self.p["hand_th"] + np.linspace(0, 2 * np.pi, p["pairs"] + 2)[1:-1]   # around the rim, away from the hand
        return dict(f=f, s_free=s_free, s_touch=np.full_like(f, 6.91 / p["zt60_touch"]),
                    s_wall=np.full_like(f, 6.91 / p["zt60_wall"]), m=m_disc, sh_pair=sh_pair, sh_wall=sh_wall,
                    th=th, n=n)

    # -------------------------------------------------------------------------------------------- stroke plumbing
    def skin_hit(self, t, k, v, pts, rc, hold=0.0, hold_s=0.0, mass_scale=1.0):
        self.skin_events.append(dict(t=t, k=dict(k, mass=k["mass"] * mass_scale), v=v, pts=pts, rc=rc, hold=hold,
                                     hold_s=hold_s, r=float(np.mean([q[0] for q in pts])), th=float(np.mean([q[1] for q in pts]))))

    def build_drum(self):
        d = Drum([(self.skin, -1.0), (self.probe, -1.0)], volume=1.0e4, fs=FS, os=self.os)
        d.mic(0, self.p["mic_deg"], self.p["mic_phi"], self.p["mic_R"])
        h = self.probe
        # rim force F = T * sum_k k_k^2 avol_k q_k (axisymmetric modes only carry a net force). The engine's mic sums
        # weight * modal acceleration, so these weights give d2F/dt2; on axis (theta 0) only the m = 0 group reaches it.
        # The engine keeps its outputs in float32, and integrating d2F/dt2 twice turned that rounding into a drift of
        # tenths of a newton (tak impulse came out negative). So the weights are divided by w_k^2: each mode's
        # acceleration is -w^2 q + F_c W / M, so the output is F_rim - S F_c exactly, S = sum c_k W_k / (w_k^2 M_k)
        # (= 1 for a complete set: the static rim reaction equals the push). F_c is put back in _rim_force.
        self.c_rim = np.where(h["m"] == 0, h["T"] * h["kk"] ** 2 * h["avol"], 0.0)
        d.mics[1] = -self.c_rim / h["w2"]
        d.mic_th[1] = 0.0
        self.skin_events.sort(key=lambda e: e["t"])
        for e in self.skin_events:
            k = e["k"]
            for hd in (0, 1):
                d.strike(e["t"], hd, lumped(k["mass"], k["K"], k["alpha"], k["lam"], e["v"], e["hold"], e["hold_s"]),
                         [list(e["pts"])], rc=e["rc"])
        return d


def dajre(size=0.28, tune=298.5, pairs=5, **kw):
    """size: head diameter (m); tune: the skin's note f01 (Hz, as heard: air loaded); pairs: number of zil pairs"""
    return Dajre(size=size, tune=tune, pairs=pairs, **kw)


def _jit(j, seed):
    r = np.random.default_rng(int(abs(seed * 1e4)) % (2 ** 31))
    return float(j) * r.uniform(-1, 1), float(j) * r.uniform(-1, 1)


def _spot(r, th, rad, n=4, spread=0.12):
    """a patch of fingers: n points around (r, th)"""
    return [(float(np.clip(r + spread * rad * np.cos(2.1 * i), 0.0, 0.985)), th + spread * np.sin(2.1 * i)) for i in range(n)]


# ------------------------------------------------------------------------------------------------ strokes
def dum(dj, t, v=4.0, r=None, th=0.4, j=0.0):
    """open bass stroke: flat fingers toward the centre, bounce off"""
    k = dj.p["dum"]; dr, dt_ = _jit(j, t + 0.1)
    r = (k["r"] if r is None else r) + 0.05 * dr; th = th + 0.4 * dt_
    # four flat fingers: a curved patch about 6 cm long, 2 cm deep, around radius r
    pts = [(r - 0.06, th - 0.3), (r + 0.06, th - 0.1), (r + 0.06, th + 0.1), (r - 0.06, th + 0.3)]
    dj.skin_hit(t, k, v, pts, k["rc"])


def tak(dj, t, v=4.0, r=None, th=0.5, j=0.0, rim=None):
    """fingertip at the edge. On a def the finger lands across the hoop: the tip takes the skin right at its edge and
    the pad takes the wood, which is what throws the zils. `rim` = how much of the blow the wood gets (0..1)."""
    k = dj.p["tak"]; dr, dt_ = _jit(j, t + 0.2)
    r = (k["r"] if r is None else r) + 0.01 * dr
    rim = k.get("rim", 0.0) if rim is None else rim
    v = min(v, 4.3)      # above about 4.5 m/s the model tak jumps 15 dB and turns harsh; cause not found yet, so capped
    th = th + 0.3 * dt_
    dj.skin_hit(t, k, v, [(min(r, 0.975), th)], k["rc"])
    if rim > 0:
        z = dj.zils; i = int(np.argmin(np.abs(np.angle(np.exp(1j * (z["th"] - th))))))
        dj.frame_events.append(dict(kind="tap", t=t, v=v * rim, th=th, mass=0.012, K=3.0e7, alpha=1.6, lam=0.3, pair=i))


def slap(dj, t, v=2.5, r=None, th=0.9, j=0.0):
    """open hand lands and stays on the skin for a moment"""
    k = dj.p["slap"]; dr, dt_ = _jit(j, t + 0.3)
    r = (k["r"] if r is None else r) + 0.05 * dr
    dj.skin_hit(t, k, v, _spot(r, th + 0.3 * dt_, 1.0, 4, 0.13), k["rc"], hold=k["hold"], hold_s=k["hold_s"])


def jingle_tap(dj, t, v=3.0, pair=None, j=0.0):
    """a finger hits the frame right next to a zil pair (the rim takes the blow); the side of the finger brushes the
    skin at its very edge, so the skin only answers faintly"""
    z = dj.zils; dr, dt_ = _jit(j, t + 0.4)
    i = (z["th"].size // 2) if pair is None else int(pair) % z["th"].size
    th = float(z["th"][i]) + 0.15 * dt_
    dj.frame_events.append(dict(kind="tap", t=t, v=v, th=th, mass=0.012, K=3.0e7, alpha=1.6, lam=0.3, pair=i))
    k = dict(dj.p["tak"])
    dj.skin_hit(t + 0.0004, k, 0.5 * v, [(0.975, th)], k["rc"], mass_scale=0.3)


def shake(dj, t, v=0.35, dur=0.6, f=7.0, j=0.0):
    """the holding hand shakes the frame along its axis: v is the peak hand speed (m/s), f the shake rate (Hz);
    the skin is not touched"""
    dj.frame_events.append(dict(kind="shake", t=t, v=v, dur=dur, f=f))


def roll(dj, t, v=3.5, n=14, rate=16.6, j=0.3, cresc=0.4):
    """finger roll: alternating fingertip taks near the edge, `rate` strokes a second (16.6 = median of master
    players on tarabuka, measured), getting louder by `cresc`"""
    for i in range(n):
        w = 1.0 - cresc + cresc * i / max(n - 1, 1)
        tak(dj, t + i / rate, v * w, r=0.955 + 0.01 * (i % 2), th=0.5 + 0.5 * (i % 2), j=j)


STROKES = dict(dum=dum, tak=tak, slap=slap, jingle=jingle_tap, shake=shake, roll=roll)


# ------------------------------------------------------------------------------------------------ the frame
@nb.njit(cache=True)
def _frame(n, dt, M, I, a, kh, ch, kr, cr, thh, mh, ka, ca, Fskin, Mc, Ms, Farm, tap_i, tap_v, tap_c, tap_s, tap_m, tap_K,
           tap_al, tap_lam, out_z, out_c, out_s):
    """rigid frame: z, psi_c, psi_s (edge lift at azimuth th = z + a (psi_c cos th + psi_s sin th)), held at the rim
    point thh by a hand of mass mh through the grip (kh, ch); the wrist resists rocking (kr, cr); the arm holds the
    hand (ka, ca) and pushes it with Farm (the shake). Fskin/Mc/Ms: force and moments from the skin per sample;
    taps: a finger mass hitting the rim (Hunt-Crossley)."""
    z = 0.0; vz = 0.0; pc = 0.0; vc = 0.0; ps = 0.0; vs = 0.0; zh = 0.0; vh = 0.0
    NT = tap_i.shape[0]
    fy = np.zeros(NT); fv = np.zeros(NT); live = np.zeros(NT, np.bool_)
    nt = 0
    ch_ = np.cos(thh); sh_ = np.sin(thh)
    for i in range(n):
        while nt < NT and tap_i[nt] <= i:
            live[nt] = True
            fy[nt] = z + a * (pc * tap_c[nt] + ps * tap_s[nt]); fv[nt] = tap_v[nt]
            nt += 1
        F = Fskin[i]; Qc = Mc[i]; Qs = Ms[i]
        for k in range(NT):
            if live[k]:
                ze = z + a * (pc * tap_c[k] + ps * tap_s[k])
                ve = vz + a * (vc * tap_c[k] + vs * tap_s[k])
                d = fy[k] - ze
                f = 0.0
                if d > 0.0:
                    f = tap_K[k] * d ** tap_al[k] * (1.0 + tap_lam[k] * (fv[k] - ve))
                    if f < 0.0:
                        f = 0.0
                fv[k] -= dt * f / tap_m[k]
                fy[k] += dt * fv[k]
                F += f; Qc += f * a * tap_c[k]; Qs += f * a * tap_s[k]
                if d < -0.01 and fv[k] < 0.0:
                    live[k] = False
        # grip at the rim point thh, the wrist against rocking, the arm on the hand
        e = z + a * (pc * ch_ + ps * sh_) - zh
        ev = vz + a * (vc * ch_ + vs * sh_) - vh
        fh = -(kh * e + ch * ev)
        F += fh; Qc += fh * a * ch_ - kr * pc - cr * vc; Qs += fh * a * sh_ - kr * ps - cr * vs
        Fh = -fh - ka * zh - ca * vh + Farm[i]
        vz += dt * F / M; vc += dt * Qc / I; vs += dt * Qs / I; vh += dt * Fh / mh
        z += dt * vz; pc += dt * vc; ps += dt * vs; zh += dt * vh
        out_z[i] = z; out_c[i] = pc; out_s[i] = ps


# ------------------------------------------------------------------------------------------------ the zils
@nb.njit(cache=True)
def _zils(n, dt, A, gax, mug, hs, G, e_pair, e_wall, m, f, s_free, s_touch, s_wall, sh_pair, sh_wall, tau_pair, tau_wall,
          x0, kick_i, kick_d, kick_v, imp_log, out):
    """A: (pairs, n) frame acceleration along the axis at each pair. Disc 2p is the front one (nearer the skin side,
    lower coordinate), 2p+1 the back one; slot walls at 0 and G in the frame's reference.
    Every impact kicks the disc's modes by J * shape * H(w tau) / (m/4); H is the spectrum of a half-sine force of
    the Hertz contact time tau = tau_ref * (u / 1 m/s)^-0.2. out: radiated modal acceleration summed per disc."""
    ND, K = f.shape
    NP = ND // 2
    x = x0.copy(); v = np.zeros(ND)
    cr = np.zeros((ND, K)); ci = np.zeros((ND, K))           # complex modal state: velocity = real part
    w = 2 * np.pi * f
    nimp = 0
    touch_pair = np.zeros(NP, np.bool_); touch_wall = np.zeros(ND, np.bool_)
    nk = 0
    for i in range(n):
        while nk < kick_i.shape[0] and kick_i[nk] <= i:      # a finger flicks a disc directly
            v[kick_d[nk]] += kick_v[nk]; nk += 1
        # motion relative to the frame
        for p in range(NP):
            for q in range(2):
                dsc = 2 * p + q
                fr = -mug * np.tanh(v[dsc] / 0.005)
                v[dsc] += dt * (-A[p, i] + gax + fr)
                x[dsc] += dt * v[dsc]
        touch_pair[:] = False; touch_wall[:] = False
        for p in range(NP):
            lo = 2 * p; hi = 2 * p + 1
            for it in range(3):
                # front wall
                if x[lo] < 0.0:
                    x[lo] = 0.0
                    if v[lo] < 0.0:
                        u = -v[lo]
                        v[lo] = e_wall * u if u > 0.004 else 0.0
                        if u > 0.004 and nimp < imp_log.shape[0]:
                            imp_log[nimp, 0] = i; imp_log[nimp, 1] = lo; imp_log[nimp, 2] = u; imp_log[nimp, 3] = 1; nimp += 1
                        _kick(cr, lo, m * (1 + e_wall) * u, sh_wall, w, tau_wall * max(u, 1e-3) ** -0.2, m)
                    touch_wall[lo] = True
                # back wall
                if x[hi] + hs > G:
                    x[hi] = G - hs
                    if v[hi] > 0.0:
                        u = v[hi]
                        v[hi] = -e_wall * u if u > 0.004 else 0.0
                        if u > 0.004 and nimp < imp_log.shape[0]:
                            imp_log[nimp, 0] = i; imp_log[nimp, 1] = hi; imp_log[nimp, 2] = u; imp_log[nimp, 3] = 1; nimp += 1
                        _kick(cr, hi, -m * (1 + e_wall) * u, sh_wall, w, tau_wall * max(u, 1e-3) ** -0.2, m)
                    touch_wall[hi] = True
                # disc on disc
                if x[hi] - x[lo] < hs:
                    mid = 0.5 * (x[hi] + x[lo]); x[lo] = mid - 0.5 * hs; x[hi] = mid + 0.5 * hs
                    vr = v[hi] - v[lo]
                    if vr < 0.0:
                        u = -vr; vc = 0.5 * (v[hi] + v[lo])
                        ee = e_pair if u > 0.004 else 0.0
                        v[lo] = vc - 0.5 * ee * u; v[hi] = vc + 0.5 * ee * u
                        J = m * 0.5 * (1 + ee) * u
                        if u > 0.004 and nimp < imp_log.shape[0]:
                            imp_log[nimp, 0] = i; imp_log[nimp, 1] = lo; imp_log[nimp, 2] = u; imp_log[nimp, 3] = 0; nimp += 1
                        tp = tau_pair * max(u, 1e-3) ** -0.2
                        _kick(cr, lo, -J, sh_pair, w, tp, m)
                        _kick(cr, hi, J, sh_pair, w, tp, m)
                    touch_pair[p] = True
        # ring
        for dsc in range(ND):
            p = dsc // 2
            acc = 0.0
            for k in range(K):
                s = s_free[dsc, k]
                if touch_pair[p]:
                    s += s_touch[dsc, k]
                if touch_wall[dsc]:
                    s += s_wall[dsc, k]
                g = np.exp(-s * dt); c = np.cos(w[dsc, k] * dt); sn = np.sin(w[dsc, k] * dt)
                re = cr[dsc, k]; im = ci[dsc, k]
                nr = g * (re * c - im * sn); ni = g * (re * sn + im * c)
                acc += (nr - re) / dt
                cr[dsc, k] = nr; ci[dsc, k] = ni
            out[dsc, i] = acc
    return nimp


@nb.njit(cache=True)
def _kick(cr, dsc, J, sh, w, tau, m):
    """add the velocity a force impulse J gives each mode, shaped by the half-sine contact spectrum"""
    Mk = m / 4.0
    for k in range(w.shape[1]):
        x = w[dsc, k] * tau
        den = 1.0 - (x / np.pi) ** 2
        H = np.pi / 4.0 if abs(den) < 1e-6 else np.cos(x / 2.0) / den
        cr[dsc, k] += J * sh[dsc, k] * H / Mk


# ------------------------------------------------------------------------------------------------ render
def _hertz_tau(m1, m2, R, E1, E2, nu1=0.33, nu2=0.33):
    """Hertz contact time for 1 m/s: tau = 2.87 (m*^2 / (R E*^2 v))^(1/5)"""
    ms = m1 * m2 / (m1 + m2) if np.isfinite(m2) else m1
    Es = 1 / ((1 - nu1 ** 2) / E1 + (1 - nu2 ** 2) / E2)
    return 2.87 * (ms * ms / (R * Es * Es)) ** 0.2


def _contact_force(dj, d, n):
    """The hand's force on the skin, F_c(t), rebuilt from the engine's per-stroke stats on the probe head (peak force,
    time in contact): a half-sine of that peak and duration; for a stroke with a hold force, the landing pulse (the palm
    stops dead: area m v, so duration pi m v / (2 peak)) plus the hold force for hold_s. This is the approximation:
    the engine does not hand out the force history."""
    from .drum import contact_weights
    h = dj.probe
    Fc = np.zeros(n); SFc = np.zeros(n); S = []
    for i, e in enumerate(dj.skin_events):
        st = d.stats[2 * i + 1]                       # events sorted by time, skin head then probe head
        Fp, Tc = st[0], max(st[1], 1e-4)
        i0 = int(e["t"] * FS)
        if i0 >= n:
            S.append(0.0); continue
        if e["hold"] > 0:
            tp = min(np.pi * e["k"]["mass"] * e["v"] / (2 * max(Fp, 1e-6)), Tc)
            m = int(tp * FS) + 1
            pulse = Fp * np.sin(np.pi * np.arange(m) / m)
            m2 = int(e["hold_s"] * FS) + 1
            f = np.zeros(max(m, m2)); f[:m] += pulse; f[:m2] += e["hold"]
        else:
            m = int(Tc * FS) + 1
            f = Fp * np.sin(np.pi * np.arange(m) / m)
        f = f[:n - i0]
        W = contact_weights(h, [(r * h["a"], th) for r, th in e["pts"]], e["rc"])
        S.append(float(np.sum(dj.c_rim * W / (h["w2"] * h["M"]))))
        Fc[i0:i0 + len(f)] += f; SFc[i0:i0 + len(f)] += S[-1] * f
    return Fc, SFc, S


def _rim_force(dj, y_probe, d):
    """The skin pulls the rim with F = T sum_k k_k^2 avol_k q_k (axisymmetric modes; the stretch of the tension is left
    out, Eh is small). The probe gives F - S F_c; F_c is added back from _contact_force. Moments: the net rim reaction
    is put at the radius and azimuth where the hand struck (exact for the static part of an edge stroke, approximate
    for the ringing). Returns F, Mc, Ms at 48 kHz."""
    n = len(y_probe)
    Fc, SFc, S = _contact_force(dj, d, n)
    F = y_probe + SFc
    dj.Fc = Fc; dj.S = S
    Mc = np.zeros(n); Ms = np.zeros(n)
    ev = dj.skin_events
    # split the force between strokes in time: each stroke owns the samples from its start to the next stroke's start
    for i, e in enumerate(ev):
        i0 = int(e["t"] * FS); i1 = int(ev[i + 1]["t"] * FS) if i + 1 < len(ev) else n
        rr = e["r"] * dj.a
        Mc[i0:i1] = F[i0:i1] * rr * np.cos(e["th"]); Ms[i0:i1] = F[i0:i1] * rr * np.sin(e["th"])
    return F, Mc, Ms


def render(events, dur, dj=None, parts=False, **inst):
    """events: list of dicts {'t', 'st', 'v', 'j', ...extra keyword args of the stroke}; returns mono float64 at
    48 kHz (pressure in Pa at 0.4 m). parts=True also returns (skin, zils, frame info) for the checks."""
    dj = dj or Dajre(**inst)
    for e in sorted(events, key=lambda e: e["t"]):
        kw = {k: v for k, v in e.items() if k not in ("t", "st")}
        STROKES[e["st"]](dj, e["t"], **kw)
    n = int(dur * FS)
    p = dj.p
    # skin
    if dj.skin_events:
        d = dj.build_drum()
        y = d.render(dur)
        skin = y[0][:n]; F, Mc, Ms = _rim_force(dj, y[1][:n], d)
        dj.stats = d.stats
    else:
        skin = np.zeros(n); F = np.zeros(n); Mc = np.zeros(n); Ms = np.zeros(n)
    skin = np.pad(skin, (0, n - len(skin))); F = np.pad(F, (0, n - len(F))); Mc = np.pad(Mc, (0, n - len(Mc))); Ms = np.pad(Ms, (0, n - len(Ms)))
    # frame, at 4 x 48 kHz
    OS = 4; nn = n * OS; dt = 1.0 / (FS * OS)
    up = lambda x: np.repeat(x, OS)
    M = p["frame_mass"]; a = dj.a; I = M * a * a / 2; mh = p["hand_mass"]
    kh = p["grip_k"]; chh = 2 * p["grip_zeta"] * np.sqrt(kh * M * mh / (M + mh))
    wr = 2 * np.pi * p["wrist_f"]; kr = I * wr * wr; cr = 2 * p["hand_zeta"] * np.sqrt(kr * I)
    wa = 2 * np.pi * p["arm_f"]; ka = (M + mh) * wa * wa; ca = 2 * p["hand_zeta"] * np.sqrt(ka * (M + mh))
    Farm = np.zeros(nn); taps = []
    tt = np.arange(nn) * dt
    for e in dj.frame_events:
        if e["kind"] == "shake":
            # the arm drives hand + frame to a velocity v sin(2 pi f t) under a sqrt-sine window: F = (M + mh) dv/dt
            s = (tt >= e["t"]) & (tt < e["t"] + e["dur"])
            u = tt[s] - e["t"]
            win = np.sin(np.pi * u / e["dur"]) ** 0.5
            vel = np.zeros(nn); vel[s] = e["v"] * win * np.sin(2 * np.pi * e["f"] * u)
            Farm += (M + mh) * np.gradient(vel, dt)
        elif e["kind"] == "tap":
            taps.append(e)
    taps.sort(key=lambda e: e["t"])
    arr = lambda k, tp=float: np.array([e[k] for e in taps], tp) if taps else np.zeros(0, tp)
    oz = np.zeros(nn); oc = np.zeros(nn); osn = np.zeros(nn)
    _frame(nn, dt, M, I, a, kh, chh, kr, cr, p["hand_th"], mh, ka, ca, up(F), up(Mc), up(Ms), Farm,
           np.array([int(e["t"] / dt) for e in taps], np.int64) if taps else np.zeros(0, np.int64),
           arr("v"), np.cos(arr("th")), np.sin(arr("th")), arr("mass"), arr("K"), arr("alpha"), arr("lam"), oz, oc, osn)
    # acceleration of the rim at each pair, at 2 x 48 kHz for the bouncing
    ZO = 2; step = OS // ZO; dtz = 1.0 / (FS * ZO)
    z = dj.zils
    oz2, oc2, os2 = oz[::step], oc[::step], osn[::step]
    edge = np.array([oz2 + a * (oc2 * np.cos(th) + os2 * np.sin(th)) for th in z["th"]])
    vel = np.gradient(edge, dtz, axis=1); A = np.gradient(vel, dtz, axis=1)
    g = 9.81; tilt = np.radians(p["tilt_deg"])
    hs = p["zstack"]; G = 2 * hs + p["zplay"]
    x0 = np.zeros(z["n"])
    for q in range(p["pairs"]):                       # at rest: gravity along the tilted axis stacks them at the back
        x0[2 * q + 1] = G - hs; x0[2 * q] = G - 2 * hs
    tau_pair = _hertz_tau(z["m"], z["m"], 0.5e-3, BRASS["E"], BRASS["E"])     # rim edge on a dome, 0.5 mm radius
    tau_wall = _hertz_tau(z["m"], np.inf, 2e-3, BRASS["E"], 1.0e10)            # brass on wood (end grain ~10 GPa)
    imp = np.zeros((200000, 4))
    zo = np.zeros((z["n"], n * ZO))
    # a jingle tap also catches the front disc of that pair with the fingertip (effective mass 4 g, restitution 0.3
    # for flesh on brass): it leaves at v (1 + e) m_tip / (m_tip + m_disc) toward the back disc
    kt = sorted([e for e in taps if e.get("pair") is not None], key=lambda e: e["t"])
    kick_i = np.array([int(e["t"] * FS * ZO) for e in kt], np.int64)
    kick_d = np.array([2 * e["pair"] for e in kt], np.int64)
    kick_v = np.array([e["v"] * 1.3 * 0.004 / (0.004 + z["m"]) for e in kt], float)
    nimp = _zils(n * ZO, dtz, A, g * np.sin(tilt), p["mu_pin"] * g * np.cos(tilt), hs, G, p["e_pair"], p["e_wall"], z["m"],
                 z["f"], z["s_free"], z["s_touch"], z["s_wall"], z["sh_pair"], z["sh_wall"], tau_pair, tau_wall, x0,
                 kick_i, kick_d, kick_v, imp, zo)
    # radiation: each disc as a small source of area pi b^2 moving with efficiency eta, at the mic distance
    R = p["mic_R"]; S = np.pi * p["zb"] ** 2
    from scipy.signal import resample_poly
    jing = np.zeros(n)
    for i in range(z["n"]):
        dist = np.hypot(R, dj.a * 0.9)                 # the rim is off the mic's axis
        delay = int(round((dist - R) / C * FS))
        yi = RHO * p["zeta_rad"] * S / (2 * np.pi * dist) * resample_poly(zo[i], 1, ZO)[:n]
        jing[delay:] += yi[:n - delay]
    out = skin + jing
    if parts:
        return out, dict(skin=skin, jing=jing, F=F, z=oz[::OS], edge=edge[:, ::ZO], imp=imp[:nimp], dj=dj,
                         tau_pair=tau_pair, tau_wall=tau_wall)
    return out
