"""Dajre: the def built on the engine parts kit.py uses (shell, fingertip law, rim modes). No samples, no noise
generators (the only randomness is in which frame modes exist and in contact roughness, as in kit.py).

How it differs from dajre.py, each a physical part:
  rim force   read straight off the engine: the skin's pull on the hoop per number of waves round the rim
              (Drum.hoop). m = 0 is the net push on the frame, m = 1 the two rocking moments. Replaces dajre.py's
              probe skin + half-sine contact force (15 % too large).
  hands       the fingertip law of kit.py (F1 = force at 1 mm of squash, alpha), loss lam near 0.1, fingers that land
              one by one (dum, slap), contact roughness per stroke.
  skin        the m >= 2 rim modes moved onto the real def's lines (743, 943, 1045 Hz), as kit.darabuka's "ring" does.
  frame wood  the wooden ring's own modes, drawn at their density (kit.shell_ir with the frame's dimensions), driven by
              the skin's pull on the hoop and by fingers that hit the wood.
  zils        each brass disc is a rigid body on its pin (slides along it, rocks on it) carrying its own plate modes.
              Discs meet rim to rim at several points round the rim (a hammered zil is not flat), the outer domes meet
              the wood at the slot ends. Every contact is a Hertz contact with loss (Hunt-Crossley) that pushes the
              disc AND its modes, and that sees the modes' own motion: a ringing disc lying on its partner claps on it
              many times a millisecond (a fine metallic buzz), and that is also what damps a pair that touches.
              Solved at 768 kHz so a 30-70 microsecond brass contact takes 25-50 steps.
"""
import os
import numpy as np
import numba as nb
from .drum import Drum, make_head, lumped, RHO, C
from . import dajre as D1

FS = 48000
HERE = os.path.dirname(os.path.abspath(__file__))

P = dict(D1.P)
P.update(
    # skin lines measured on the real def (dum and tak partials): (m, n) -> Hz
    tune_lines={(2, 1): 743.0, (3, 1): 943.0, (1, 2): 1045.0},
    mic_near=0, near_h=0.25, near_off=0.07, near_phi=0.6,
    # hands (kit.py law: F1 = N at 1 mm of squash, alpha; fingertip lam near 0.1). Started from the tarabuka's
    # hands; dum F1 3.7 -> 6 (attack 7 ms with 3.7, 2.9 ms with 10; real 5.1), slap hold 9.2 -> 3 N for 0.25 s (the hand
    # rests on the skin and mutes the note, it does not press the frame away)
    dum=dict(mass=0.025, F1=6.0, alpha=1.52, lam=0.2, rc=0.0063, r=0.42, fingers=4, gap_ms=0.5, rough=0.08, rough_hz=1900.0),
    tak=dict(mass=0.0025, F1=60.0, alpha=1.8, lam=0.1, rc=0.0035, r=0.96, rim=0.4, rough=0.0, rough_hz=1900.0),
    slap=dict(mass=0.0092, F1=1.8, alpha=1.9, lam=0.6, rc=0.0077, r=0.66, fingers=3, gap_ms=0.73, hold=3.0, hold_s=0.45, rough=0.08, rough_hz=1900.0),
    # the mic: 40 cm, 60 deg off the axis (25 in dajre.py: the rim modes m >= 2 came out 13-20 dB under the
    # real ones)
    mic_deg=60.0,
    # the (1,1) pair: 0.6 % apart made its 538 Hz line beat and read T60 0.40 s (set 0.74); 0.2 % reads 0.73
    split=0.002,
    # frame wood (kit.shell_ir): ring 28 cm, 5.5 cm deep, 11 mm hardwood
    frame_shell=dict(area=2 * np.pi * 0.14 * 0.055, h=0.011, cL=4000.0, rho=700.0, eta=0.03, R=0.4, gain=1.0, f0=4500.0,
                     f1=2100.0, stiff=1.0, fmin=450.0),
    shell_on=1,
    # zils, contact model
    # held more upright than in dajre.py (tilt of the pins 8 deg, not 20) and a smoother pin (mu 0.15): the pairs
    # lie lighter on each other, so the ringing frame keeps them chattering under a dum. jkick: how much of the finger's
    # speed a jingle tap hands straight to the near disc (dajre.py: all of it); 0.3 = the finger mostly takes the
    # wood.
    tilt_deg=8.0,
    back_g=0.9, back_fc=400.0,
    zils2=1, zos=16, jkick=0.3, nrim=6, rim_wav=15e-6, e_pair=0.6, e_wall=0.35, v_ref=0.5, zR_rim=0.5e-3, zR_apex=3e-3, E_wood=1.0e10,
    # zfric 0.35 (brass hole on a steel nail) is set in data/params_dajre.json, which the renders use; the default here
    # stays as before. With 0.15 a dum's jolt throws the pairs into a free flight along the pin that comes back 60-90 ms
    # later as one crash (98 impacts > 2 cm/s at 60-90 ms, none at 10-60 ms; in a dum's band-by-time picture 5-16 kHz at
    # 90-130 ms sat +12..+16 dB over the real def). 0.35 removes the crash but also most of the zils' sound under
    # dum/tak/slap.
    tilt_f=15.0, tilt_max=0.12, zt60=0.30, zt60_exp=0.5, zfric=0.15,
    # the one zil level number, set so the four classes' zil shares sit on the real ones together
    zeta_rad=0.35,
)


class Dajre2(D1.Dajre):
    def __init__(self, seed=7, os=4, **kw):
        self.p = p = dict(P); p.update({k: v for k, v in kw.items() if v is not None})
        self.seed = seed; self.os = os
        self.a = a = p["size"] / 2
        self.skin = self._head2(a, p["ftop"], seed)
        self.zils = self._zils()
        self.skin_events = []; self.frame_events = []

    def _head2(self, a, ftop, seed):
        h = self._head(a, ftop, seed)
        if not self.p.get("tune_lines"):
            return h
        # move the measured lines (both members of each pair) by a factor, keep everything else
        for (m, n), ft in self.p["tune_lines"].items():
            for o in (0, 1):
                ks = np.where((h["m"] == m) & (h["ori"] == o))[0]
                if len(ks) >= n:
                    k = ks[np.argsort(h["j"][ks])[n - 1]]
                    fac = ft / h["f"][k]
                    h["w2"][k] *= fac ** 2; h["f"][k] *= fac
        return h

    def build_drum(self):
        p = self.p
        d = Drum([(self.skin, -1.0)], volume=1.0e4, fs=FS, os=self.os)
        d.mic(0, p["mic_deg"], p["mic_phi"], p["mic_R"])
        if p.get("mic_near"):
            d.mic_near(0, off=p["near_off"], height=p["near_h"], phi=p["near_phi"])
        d.hoop(8)
        self.skin_events.sort(key=lambda e: e["t"])
        for e in self.skin_events:
            d.strike(e["t"], 0, e["st"], [e["pts"]], rc=e["rc"])
        return d


def dajre(size=0.28, tune=298.5, pairs=5, **kw):
    return Dajre2(size=size, tune=tune, pairs=pairs, **kw)


# ------------------------------------------------------------------------------------------------ hands
def _hand(k, v, hold=0.0, hold_s=0.0, mass=None):
    K = k["F1"] / 1e-3 ** k["alpha"]
    m = k["mass"] if mass is None else mass
    st = lumped(m, K, k["alpha"], k["lam"], v, hold=hold, hold_s=hold_s,
                rough=k.get("rough", 0.0), rough_hz=k.get("rough_hz", 1900.0))
    if k.get("hold_ramp_s"):
        st["hold_ramp_s"] = k["hold_ramp_s"]
    if k.get("tip"):
        # a finger is not one rigid mass. Only its end (pulp + distal bone, share `tip` of the stroke's mass)
        # touches the skin; the rest of the hand is behind soft lossy tissue (stiffness tk N/m, damping tc N s/m:
        # fingertip impedance measurements give a few hundred to ~1000 N/m and 1-4 N s/m). Two coordinates in modal
        # form: 0 = the whole finger moving as one (mass m), 1 = the tip moving against the hand (shape (1, -m1/m2)).
        # Without it a 6 g rigid finger loads the skin during the contact and rings with it near 180 Hz.
        m1 = k["tip"] * m; m2 = m - m1; r = m1 / m2
        M1 = m1 * (1 + r)
        st.update(S=np.ones((1, 2)), Mg=np.array([m, M1]), Kg=np.array([0.0, k["tk"] * (1 + r) ** 2]),
                  Dg=np.array([0.0, k["tc"] * (1 + r) ** 2 / M1]), gv0=np.array([v, 0.0]), g0=np.zeros(1))
    return st


def _add(dj, t, st, pts, rc, r, th):
    dj.skin_events.append(dict(t=t, st=st, pts=list(pts), rc=rc, r=r, th=th))


def _fingers(dj, t, v, k, spots, hold=0.0, hold_s=0.0):
    """kit._fingers: each finger its own small mass, a fraction of a ms to a few ms after the one before"""
    nf = len(spots)
    rng = np.random.default_rng(int(_ts(dj, t) * 48000) + 7)
    gap = k.get("gap_ms", 0.9) * 1e-3
    for i, sp in enumerate(spots):
        m = k["mass"] / nf * (1.0 - 0.12 * i) / (1.0 - 0.06 * (nf - 1))
        ti = t + gap * i * (0.6 + 0.8 * rng.random())
        r = float(np.clip(sp[0] + 0.02 * rng.normal(), 0.02, 0.97)); th = sp[1] + 0.05 * rng.normal()
        _add(dj, ti, _hand(k, v * (1.0 - 0.1 * i) * (0.92 + 0.16 * rng.random()), hold / nf, hold_s, mass=m), [(r, th)], k["rc"], r, th)


def _ts(dj, t):
    """the time a stroke's own random draws are seeded from: its time in the whole piece. dj.t_origin is where this
    render's zero sits in the piece (0 for a render that starts with the piece)."""
    o = getattr(dj, "t_origin", 0.0)
    return t + o if o else t


def _jit(j, seed):
    r = np.random.default_rng(int(abs(seed * 1e4)) % (2 ** 31))
    return float(j) * r.uniform(-1, 1), float(j) * r.uniform(-1, 1)


def _gest(dj, k):
    """the stroke's gesture keys (gesture_dajre.draw; absent = as before): the hand's contact law scaled for this
    stroke (finger tension F1, loss lam, mass that follows, spread of the fingers in time) and the landing offsets"""
    g = getattr(dj, "g", None) or {}
    if not g:
        return k, 0.0, 0.0, g
    k = dict(k)
    k["F1"] = k["F1"] * g.get("g_F1", 1.0); k["lam"] = k["lam"] * g.get("g_lam", 1.0)
    k["mass"] = k["mass"] * g.get("g_mass", 1.0)
    if "gap_ms" in k:
        k["gap_ms"] = k["gap_ms"] * g.get("g_gap", 1.0)
    return k, g.get("g_dr", 0.0), g.get("g_dth", 0.0), g


def dum(dj, t, v=4.0, r=None, th=0.4, j=0.0):
    """open bass stroke: flat fingers toward the centre, landing one by one, bounce off"""
    k, gr, gth, _ = _gest(dj, dj.p["dum"]); dr, dt_ = _jit(j, _ts(dj, t) + 0.1)
    r = (k["r"] if r is None else r) + 0.04 * dr; th = th + 0.3 * dt_
    if gr or gth:
        r = r + gr; th = th + gth
    spots = [(r, th), (r + 0.06, th + 0.25), (r - 0.05, th - 0.2), (r + 0.1, th - 0.35)][:int(k.get("fingers", 4))]
    if k.get("across"):
        # dum "across": signed radii, absent = as before. Flat fingers lying across the middle of the
        # skin, the tips past the centre and the bases short of it, so the contact points sit on a line through the
        # centre (negative r = the far side). Points on both sides of the centre cancel the m = 1 modes ((1,1) 538,
        # (1,2) 1045 Hz) that a contact on one side drives: on the real def dum those lines sit 20 and 30 dB under
        # the 297 Hz note at 4-30 ms; with the hand on one side (r 0.42) the model had them at -6 and -20.
        spots = [(abs(x) + 0.03 * dr, th + (np.pi if x < 0 else 0.0) + 0.08 * dt_) for x in k["across"]]
    _fingers(dj, t, v, k, spots)


def tak(dj, t, v=3.0, r=None, th=0.5, j=0.0, rim=None):
    """fingertip on the very edge; the pad of the finger takes the wood at the same time (that throws the zils)"""
    k, gr, gth, _ = _gest(dj, dj.p["tak"]); dr, dt_ = _jit(j, _ts(dj, t) + 0.2)
    r = min((k["r"] if r is None else r) + 0.008 * dr, 0.975)
    if gr:
        r = min(r + gr, 0.975)
    rim = k.get("rim", 0.0) if rim is None else rim
    th = th + 0.3 * dt_ + gth
    _add(dj, t, _hand(k, v), [(r, th)], k["rc"], r, th)
    if rim > 0:
        z = dj.zils; i = int(np.argmin(np.abs(np.angle(np.exp(1j * (z["th"] - th))))))
        dj.frame_events.append(dict(kind="tap", t=t + 0.0002, v=v * rim, th=th, mass=0.004, K=k["F1"] * 3 / 1e-3 ** 1.6, alpha=1.6, lam=0.1, pair=None))


def slap(dj, t, v=2.6, r=None, th=None, j=0.0):
    """fingers land one by one and stay a moment"""
    k, gr, gth, _ = _gest(dj, dj.p["slap"]); dr, dt_ = _jit(j, _ts(dj, t) + 0.3)
    # p["slap"]["th"] (absent = 0.9 as before): where round the skin the slap lands
    th = k.get("th", 0.9) if th is None else th
    r = (k["r"] if r is None else r) + 0.04 * dr; th = th + 0.3 * dt_
    if gr or gth:
        r = r + gr; th = th + gth
    spots = [(r - 0.02, th), (r + 0.05, th + 0.25), (r - 0.1, th - 0.2), (r + 0.12, th - 0.3)][:int(k.get("fingers", 3))]
    _fingers(dj, t, v, k, spots, hold=k["hold"], hold_s=k["hold_s"])


def jingle_tap(dj, t, v=3.0, pair=None, j=0.0):
    """a finger hits the frame right next to a zil pair and catches the near disc; the side of the finger brushes the
    skin at its very edge"""
    z = dj.zils; dr, dt_ = _jit(j, _ts(dj, t) + 0.4)
    i = (z["th"].size // 2) if pair is None else int(pair) % z["th"].size
    th = float(z["th"][i]) + 0.15 * dt_
    k = dj.p["tak"]
    g = getattr(dj, "g", None) or {}
    jt = dj.p.get("jtap")
    if jt:
        # p["jtap"], absent = as before: the fingertip's pulp on the wood, its own contact law (F1 = N at
        # 1 mm of squash; a pulp gives 5-20 N at 1 mm, without p["jtap"] K is the tak's F1 x 3 = 180 N)
        dj.frame_events.append(dict(kind="tap", t=t, v=v, th=th, mass=jt.get("mass", 0.008), K=jt["F1"] / 1e-3 ** jt.get("alpha", 1.6),
                                    alpha=jt.get("alpha", 1.6), lam=jt.get("lam", 0.1), pair=i))
        if g and "g_jhit" in g:
            # gesture key: how squarely the finger catches the disc (x the share of its momentum the disc gets)
            dj.frame_events[-1]["jhit"] = g["g_jhit"]
    else:
        dj.frame_events.append(dict(kind="tap", t=t, v=v, th=th, mass=0.008, K=k["F1"] * 3 / 1e-3 ** 1.6, alpha=1.6, lam=0.1, pair=i))
    js = dj.p.get("jskin")
    if js:
        # p["jskin"], absent = as before: the real def's jingle stroke is not a finger on a disc. Its band-by-time
        # picture (medians, 66 strokes) has the skin's note at -13 dB re the loudest cell at 25 ms (as loud as a tak's,
        # 10-14 dB under a dum's), the rim modes 8-19 dB under a tak's, and a top that rises over 3-10 ms (-19..-28 dB
        # in the first millisecond): the fingers land flat on the skin near the frame and the frame under them throws
        # the pairs. So: a finger pad (its own contact law, dum-like) on the skin at r, at share `vs` of the stroke
        # speed, landing `dt` after the pulp meets the wood.
        hk = dict(mass=js.get("mass", 0.006), F1=js.get("F1", 3.0), alpha=js.get("alpha", 1.52), lam=js.get("lam", 0.2),
                  rough=js.get("rough", 0.08), rough_hz=1900.0)
        rr = float(np.clip(js.get("r", 0.85) + 0.02 * dr, 0.5, 0.97))
        _add(dj, t + js.get("dt", 0.0004), _hand(hk, js.get("vs", 0.8) * v), [(rr, th)], js.get("rc", 0.0063), rr, th)
    elif g:
        # gesture keys: the finger's side lands g_jr in from the very edge and hands the skin g_js of its usual share
        kk, _, _, _ = _gest(dj, k)
        rj = 0.975 - g.get("g_jr", 0.0)
        _add(dj, t + 0.0004, _hand(kk, 0.5 * v * g.get("g_js", 1.0), mass=kk["mass"] * 0.5), [(rj, th)], kk["rc"], rj, th)
    else:
        _add(dj, t + 0.0004, _hand(k, 0.5 * v, mass=k["mass"] * 0.5), [(0.975, th)], k["rc"], 0.975, th)


def shake(dj, t, v=0.35, dur=0.6, f=7.0, j=0.0):
    dj.frame_events.append(dict(kind="shake", t=t, v=v, dur=dur, f=f))


def roll(dj, t, v=4.0, n=14, rate=16.6, j=0.3, cresc=0.4, kind=None):
    """finger roll, `rate` strokes a second, rising by cresc. On a real def (3 rolls measured) a roll is a zil roll:
    the fingers run over the frame where the pairs sit (energy at 4 kHz 3 dB under the total, centre 8 kHz in the first
    10 ms), so kind "jingle" (default, p["roll_kind"]) alternates jingle taps on two neighbouring pairs; kind "tak" is
    the edge roll of dajre.py."""
    kind = kind or dj.p.get("roll_kind", "jingle")
    for i in range(n):
        w = 1.0 - cresc + cresc * i / max(n - 1, 1)
        if kind == "tak":
            tak(dj, t + i / rate, v * w, r=0.955 + 0.01 * (i % 2), th=0.5 + 0.5 * (i % 2), j=j)
        else:
            jingle_tap(dj, t + i / rate, 0.75 * v * w, pair=1 + (i % 2), j=j)


STROKES = dict(dum=dum, tak=tak, slap=slap, jingle=jingle_tap, shake=shake, roll=roll)


# ------------------------------------------------------------------------------------------------ frame
@nb.njit(cache=True)
def _frame2(n, dt, M, I, a, kh, ch, kr, cr, thh, mh, ka, ca, Fskin, Mc, Ms, Farm, tap_i, tap_v, tap_c, tap_s, tap_m, tap_K,
            tap_al, tap_lam, out_z, out_c, out_s, out_tf, osd):
    """dajre._frame plus the finger-on-wood forces handed out per tap (for the wood's own sound)"""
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
                out_tf[k, i // osd] += f / osd
                if d < -0.01 and fv[k] < 0.0:
                    live[k] = False
        e = z + a * (pc * ch_ + ps * sh_) - zh
        ev = vz + a * (vc * ch_ + vs * sh_) - vh
        fh = -(kh * e + ch * ev)
        F += fh; Qc += fh * a * ch_ - kr * pc - cr * vc; Qs += fh * a * sh_ - kr * ps - cr * vs
        Fh = -fh - ka * zh - ca * vh + Farm[i]
        vz += dt * F / M; vc += dt * Qc / I; vs += dt * Qs / I; vh += dt * Fh / mh
        z += dt * vz; pc += dt * vc; ps += dt * vs; zh += dt * vh
        out_z[i] = z; out_c[i] = pc; out_s[i] = ps


# ------------------------------------------------------------------------------------------------ zils
def zil_bodies(dj):
    """per disc: mode frequencies, shapes at the rim (nodal diameters, orientation), at the apex, losses"""
    p = dj.p; z = dj.zils; rng = np.random.default_rng(dj.seed + 77)
    f = z["f"]; ND, K = f.shape
    keep = [i for i in range(len(D1.PLATE)) if True][:K]
    nd = np.array([D1.PLATE[i][1] for i in keep], np.int64)
    nc = np.array([D1.PLATE[i][2] for i in keep], np.int64)
    ph0 = rng.uniform(0, 2 * np.pi, (ND, K))
    # free-edge plate modes are largest at the rim; at the apex only the round ones move (opposite sign for n = 1)
    rim_amp = np.ones((ND, K))
    apex = np.where(nd == 0, np.where(nc == 1, -0.7, 0.5), 0.0)[None, :].repeat(ND, 0)
    s_free = 6.91 / (p["zt60"] * (f / 3000.0) ** (-p["zt60_exp"]))
    return dict(f=f, nd=nd, ph0=ph0, rim=rim_amp, apex=apex, s=s_free)


@nb.njit(cache=True, fastmath=True)
def _zils2(n, dt, A, Arot_c, Arot_s, gax, mug, m, It, wt, tmax, G, H, rimphi, rimoff, Kp, lamp, Kw, lamw,
           w, s, nd, ph0, rim, apex, x0, kick_i, kick_d, kick_v, osd, out, imp_log, fx_i, fx_n, fx_d, fx_a, fx_sh):
    """A[p, i]: frame acceleration along the pin at pair p (engine rate); Arot_c/_s: the frame's rocking acceleration.
    Disc 2p (front) and 2p+1 (back) of pair p. Coordinates along the pin, in the frame's reference: x = the disc's
    rim plane; the front disc's dome apex is at x - H, the back disc's at x + H; walls at 0 and G.
    Each disc: x, two tilts (tx, ty), K modes q. Rim point j of a pair (angle rimphi[p, j], waviness rimoff[p, j]):
    gap = x_hi - x_lo + b (tilt_hi - tilt_lo) . n_j + w_hi(j) - w_lo(j) + rimoff. Hertz + Hunt-Crossley on each.
    out[disc, k]: radiated sum of modal accelerations, averaged down by osd. imp_log: (step, pair, speed, kind)."""
    NP = A.shape[0]; ND = 2 * NP; K = w.shape[1]; NR = rimphi.shape[1]
    b = 0.0215
    x = x0.copy(); v = np.zeros(ND); tx = np.zeros(ND); ty = np.zeros(ND); vtx = np.zeros(ND); vty = np.zeros(ND)
    q = np.zeros((ND, K)); qd = np.zeros((ND, K))
    Mk = m / 4.0
    # shape of each mode at each rim point of its pair
    S = np.zeros((ND, NR, K))
    for dsc in range(ND):
        p = dsc // 2
        for j in range(NR):
            for k in range(K):
                S[dsc, j, k] = rim[dsc, k] * np.cos(nd[k] * (rimphi[p, j] - ph0[dsc, k]))
    cj = np.cos(rimphi); sj = np.sin(rimphi)
    inc = np.zeros((NP, NR), np.bool_); incw = np.zeros(ND, np.bool_)
    nimp = 0; nk = 0
    F = np.zeros(ND); Tx = np.zeros(ND); Ty = np.zeros(ND); Fq = np.zeros((ND, K))
    wt2 = wt * wt
    for i in range(n):
        while nk < kick_i.shape[0] and kick_i[nk] <= i:
            v[kick_d[nk]] += kick_v[nk]; nk += 1
        for dsc in range(ND):
            F[dsc] = 0.0; Tx[dsc] = 0.0; Ty[dsc] = 0.0
            for k in range(K):
                Fq[dsc, k] = 0.0
        # a finger pressing on a disc (half-sine force fx_a over fx_n steps from fx_i, mode shapes fx_sh)
        for e in range(fx_i.shape[0]):
            if fx_i[e] <= i < fx_i[e] + fx_n[e]:
                f = fx_a[e] * np.sin(np.pi * (i - fx_i[e]) / fx_n[e])
                F[fx_d[e]] += f
                for k in range(K):
                    Fq[fx_d[e], k] += f * fx_sh[e, k]
        for p in range(NP):
            lo = 2 * p; hi = lo + 1
            # rim to rim
            for j in range(NR):
                wl = 0.0; wh = 0.0
                wld = 0.0; whd = 0.0
                for k in range(K):
                    wl += S[lo, j, k] * q[lo, k]; wh += S[hi, j, k] * q[hi, k]
                    wld += S[lo, j, k] * qd[lo, k]; whd += S[hi, j, k] * qd[hi, k]
                tl = b * (tx[lo] * sj[p, j] - ty[lo] * cj[p, j]); th_ = b * (tx[hi] * sj[p, j] - ty[hi] * cj[p, j])
                g = (x[hi] + th_ + wh) - (x[lo] + tl + wl) + rimoff[p, j]
                if g < 0.0:
                    dl = -g
                    gd = (v[hi] + b * (vtx[hi] * sj[p, j] - vty[hi] * cj[p, j]) + whd) - (v[lo] + b * (vtx[lo] * sj[p, j] - vty[lo] * cj[p, j]) + wld)
                    if not inc[p, j]:
                        inc[p, j] = True
                        if nimp < imp_log.shape[0]:
                            imp_log[nimp, 0] = i; imp_log[nimp, 1] = p; imp_log[nimp, 2] = -gd; imp_log[nimp, 3] = 0; nimp += 1
                    f = Kp * dl ** 1.5 * (1.0 - lamp * gd)
                    if f > 0.0:
                        F[lo] -= f; F[hi] += f
                        Tx[lo] -= f * b * sj[p, j]; Ty[lo] += f * b * cj[p, j]
                        Tx[hi] += f * b * sj[p, j]; Ty[hi] -= f * b * cj[p, j]
                        for k in range(K):
                            Fq[lo, k] -= f * S[lo, j, k]; Fq[hi, k] += f * S[hi, j, k]
                else:
                    inc[p, j] = False
            # dome apex on the wood at each end of the slot
            for side in range(2):
                dsc = lo if side == 0 else hi
                wa = 0.0; wad = 0.0
                for k in range(K):
                    wa += apex[dsc, k] * q[dsc, k]; wad += apex[dsc, k] * qd[dsc, k]
                if side == 0:
                    g = x[lo] - H + wa; gd = v[lo] + wad; sg = 1.0
                else:
                    g = G - (x[hi] + H + wa); gd = -(v[hi] + wad); sg = -1.0
                if g < 0.0:
                    if not incw[dsc]:
                        incw[dsc] = True
                        if nimp < imp_log.shape[0]:
                            imp_log[nimp, 0] = i; imp_log[nimp, 1] = p; imp_log[nimp, 2] = -gd; imp_log[nimp, 3] = 1; nimp += 1
                    f = Kw * (-g) ** 1.5 * (1.0 - lamw * gd)
                    if f > 0.0:
                        F[dsc] += sg * f
                        for k in range(K):
                            Fq[dsc, k] += sg * f * apex[dsc, k]
                else:
                    incw[dsc] = False
        # move
        for dsc in range(ND):
            p = dsc // 2
            fr = -mug * np.tanh(v[dsc] / 0.005)
            v[dsc] += dt * (F[dsc] / m - A[p, i] + gax + fr)
            x[dsc] += dt * v[dsc]
            # rocking on the pin: a soft hold (the pin through the hole, gravity) and a stop at tmax
            ax_ = Tx[dsc] / It - wt2 * tx[dsc] - 2 * 0.3 * wt * vtx[dsc] - Arot_c[i]
            ay_ = Ty[dsc] / It - wt2 * ty[dsc] - 2 * 0.3 * wt * vty[dsc] - Arot_s[i]
            if tx[dsc] > tmax: ax_ -= 1e6 * (tx[dsc] - tmax) + 300.0 * vtx[dsc]
            if tx[dsc] < -tmax: ax_ -= 1e6 * (tx[dsc] + tmax) + 300.0 * vtx[dsc]
            if ty[dsc] > tmax: ay_ -= 1e6 * (ty[dsc] - tmax) + 300.0 * vty[dsc]
            if ty[dsc] < -tmax: ay_ -= 1e6 * (ty[dsc] + tmax) + 300.0 * vty[dsc]
            vtx[dsc] += dt * ax_; vty[dsc] += dt * ay_
            tx[dsc] += dt * vtx[dsc]; ty[dsc] += dt * vty[dsc]
            acc = 0.0
            for k in range(K):
                a_ = -w[dsc, k] * w[dsc, k] * q[dsc, k] - 2.0 * s[dsc, k] * qd[dsc, k] + Fq[dsc, k] / Mk
                qd[dsc, k] += dt * a_
                q[dsc, k] += dt * qd[dsc, k]
                acc += a_
            out[dsc, i // osd] += acc / osd
    return nimp


def _hertz_K(R, E1, E2, nu1=0.33, nu2=0.33):
    Es = 1 / ((1 - nu1 ** 2) / E1 + (1 - nu2 ** 2) / E2)
    return 4.0 / 3.0 * Es * np.sqrt(R)


# ------------------------------------------------------------------------------------------------ render
def _frame_inputs(dj, d, n):
    """net push and rocking moments of the skin on the frame, from the engine's hoop forces (N/m per angular order):
    F = 2 pi a f0, M = pi a^2 (f1c, f1s). Sign: the frame is pushed the way the hand pushes the skin."""
    a = dj.a
    hf = d.hoop_force[0].astype(np.float64)[:, :n]
    F = 2 * np.pi * a * hf[0]; Mc = np.pi * a * a * hf[2]; Ms = np.pi * a * a * hf[3]
    cf = d.contact_force[0][:n].astype(np.float64)
    sgn = 1.0 if np.dot(F, cf) >= 0 else -1.0
    return sgn * F, sgn * Mc, sgn * Ms, hf, cf


def open_back(skin, a, depth, mic_deg, R, fs_step=None, D=None):
    """the skin of an open-backed frame radiates from both faces (p["open_back"] = 1; replaces back_g).
    The engine's mic is for a skin set in an infinite wall (baffled): p_b = rho Q'/(2 pi R) at low frequency. A thin
    disc in free air is a dipole: front face and back face are monopoles of opposite sign, each with half the baffled
    pressure, the back one heard over a longer path. For a rigid disc in free air the dipole moment is the added mass
    8 rho a^3 / 3 times the acceleration, which equals two half-space monopoles D = 0.85 a apart (p/p_b = k D cos th / 2
    = 0.424 k a cos th); the frame's depth adds to the back path (D = 0.85 a + depth). The near field comes out of the
    two distances (R and R2), not from a far-field formula. Above the baffle step (115 / width Hz, the classic value
    for a finite baffle) the frame and the player's body shadow the back face and the front gets the full baffled
    level: S(f) goes 0 -> 1, front (1 + S) / 2, back (1 - S) / 2. S is second order: what a compact body scatters
    grows as (ka)^2 (Rayleigh), so at low ka the net source stays a pure dipole (a first-order S leaves a monopole
    S ~ f / fs that is 3x the dipole at 150 Hz, which a two-sided source cannot have)."""
    n = len(skin); N = 1 << int(np.ceil(np.log2(n + 4800)))
    f = np.fft.rfftfreq(N, 1 / FS)
    th = np.radians(mic_deg)
    D = (0.85 * a + depth) if D is None else D
    fs_step = 115.0 / (2 * a) if fs_step is None else fs_step
    R2 = np.sqrt(R * R + D * D + 2 * R * D * np.cos(th))
    u = 1j * f / fs_step
    S = u * u / (1 + np.sqrt(2) * u + u * u)
    H = (1 + S) / 2 - (1 - S) / 2 * (R / R2) * np.exp(-2j * np.pi * f * (R2 - R) / C)
    return np.fft.irfft(np.fft.rfft(skin, N) * H, N)[:n]


LAST = {}


def room_feed(d, a, depth, open_b, fs_step=None, D=None):
    """p["room"] = 1, absent = as before: what the room hears from the skin. The mic hears the skin from
    one direction; the room hears what it radiates into ALL directions. A mode with m waves round the rim radiates
    with the polar pattern J_m(k a sin th): nothing on the axis for m >= 1, so a mic near the axis hears the (1,1)
    rocking mode (538 Hz) only through the room, which needs tens of ms to fill (on the real def the
    538 line grows 9-14 dB over its first 30-50 ms in every stroke class, dum, slap, tak, jingle, while 297 Hz peaks at
    10-16 ms). Per order m: the far mic's channel (drum.render keep_orders) times the rms of the order's pattern over
    the half space in front, G_m(f)^2 = int_0^pi/2 J_m(k a sin th)^2 sin th dth (G_0 -> 1 at low f, so the round
    modes feed the room as before). With the open back, the round modes' power is the two-sided dipole's, averaged
    over the whole sphere (far field of open_back's front/back pair). Returns the skin's room feed at 48 kHz."""
    from scipy.special import jv
    ch = d.order_ch[0]; NG, n = ch.shape
    N = 1 << int(np.ceil(np.log2(n + 4800)))
    f = np.fft.rfftfreq(N, 1 / FS); k = 2 * np.pi * f / C
    th = (np.arange(64) + 0.5) / 64 * np.pi / 2; dth = th[1] - th[0]
    x = k[:, None] * a * np.sin(th)[None, :]
    out = np.zeros(len(f), complex)
    for m in range(NG):
        if not np.any(ch[m]):
            continue
        G = np.sqrt((jv(m, x) ** 2 * np.sin(th)[None, :]).sum(1) * dth)
        out += np.fft.rfft(ch[m], N) * (1j) ** m * G
    if open_b:
        Dd = (0.85 * a + depth) if D is None else D
        fs_ = 115.0 / (2 * a) if fs_step is None else fs_step
        u = 1j * f / fs_; S = u * u / (1 + np.sqrt(2) * u + u * u)
        # two half-strength faces of opposite sign D apart, power over the whole sphere (= 1 - sin(kD)/(kD), which
        # -> 1 = the baffled front's power over its half space once kD is large); shadowed (S -> 1): the front alone
        Pd = 1 - np.sinc(k * Dd / np.pi)
        S2 = np.abs(S) ** 2
        out *= np.sqrt(S2 + (1 - S2) * Pd)
    return np.fft.irfft(out, N)[:n]


def room_src(y):
    """the signal chain.room should be fed for the def's mic signal y: the room feed of the last render if it has one
    (p["room"]), else y itself (as before)"""
    r = LAST.get("room")
    return r if r is not None and len(r) == len(y) else y


def slot_acc(hfw, a, th_slots, sp, gain, seed=11, ME=8, fmax=11000.0, fs=FS):
    """p["slot_g"] > 0, absent or 0 = as before: the wood's own vibration where each zil pin sits.
    The frame is not only a rigid ring on a hand: its wall modes (the same ones kit.shell_from draws for the wood's
    sound: same seed, same frequencies and losses, same hoop low-pass) shake the pin ends within a millisecond of the
    touch. At a few kHz a micrometre of wall motion is tens of g, far more than the gravity holding a resting pair on
    its stop, so a pair lying on its pin and on its partner chatters from the first millisecond instead of riding the
    frame's slow push. Acceleration along the pin at slot angle th from hoop force order m (cos/sin part):
    trig(m th) * sum_k (Q / M_mode) psi_k H_k(w), psi_k ~ N(0, 1) the mode's shape at the pin end (its share along the
    pin times where along the depth the pin is held), `gain` the share of the wall's motion that is along the pin.
    Returns [n_slots, n] in m/s^2 at fs."""
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(seed * 100); wrng = np.random.default_rng(seed * 100 + 31337)
    n = hfw.shape[1]; L = int(0.25 * fs)
    w = 2 * np.pi * np.fft.rfftfreq(2 * L, 1 / fs)
    NE = 2 * (ME + 1)
    dens = sp["area"] * np.sqrt(3) / (sp["h"] * sp["cL"]) / NE
    Mm = sp["rho"] * sp["area"] * sp["h"] / 4
    base = sp["h"] * sp["cL"] / (a * a * 2 * np.pi * np.sqrt(12))
    s_h = 1j * w / (2 * np.pi * sp.get("f_hoop", 2000.0)); s_m = 1j * w / (2 * np.pi * sp["fmin"])
    filt = 1 / (1 + s_h) ** 2 * s_m ** 2 / (1 + s_m) ** 2
    out = np.zeros((len(th_slots), n))
    win = np.hanning(2 * L)[L:]
    for m in range(ME + 1):
        cut = sp["f0"] if m == 0 else sp["f1"] if m == 1 else sp["stiff"] * base * m * (m * m - 1) / np.sqrt(m * m + 1)
        cut = max(cut, sp["fmin"])
        for part in range(2):
            if m == 0 and part == 1:
                continue
            k = int((fmax - cut) * dens) + 1
            f = cut + (np.arange(k) + rng.uniform(0.15, 0.85, k)) / dens
            f = f[f < fmax]
            if not np.any(hfw[2 * m + part]) or len(f) == 0:
                continue
            Q = (2 if m == 0 else 1) * np.pi * a
            psi = wrng.normal(0, 1, len(f))
            eta_f = sp["eta"] * (f / 500.0) ** (-sp.get("eta_exp", 0.0))
            Hh = np.zeros(len(w), complex)
            for fn, gn, en in zip(f, psi, eta_f):
                wn = 2 * np.pi * fn
                Hh += gain * gn * Q / Mm * (-w * w) / (wn * wn - w * w + 1j * en * wn * w)
            ir = np.fft.irfft(Hh * filt)[:L] * win
            y = fftconvolve(hfw[2 * m + part], ir)[:n]
            for i, th in enumerate(th_slots):
                out[i] += (np.cos(m * th) if part == 0 else np.sin(m * th)) * y
    return out


def render(events, dur, dj=None, parts=False, t_origin=0.0, jf_skip=0, **inst):
    """events: dicts {'t', 'st', 'v', 'j', ...}; returns mono float64 at 48 kHz, Pa at the mic (0.4 m).
    t_origin: where this render's zero sits in the whole piece, in seconds (the strokes' own random draws are seeded
    from their time in the piece, so a part rendered on its own draws what the whole piece would). jf_skip: how many
    finger catches on a zil came before this part (each takes one draw of where on the disc it lands)."""
    from scipy.signal import resample_poly
    from . import kit
    dj = dj or Dajre2(**inst)
    dj.t_origin = t_origin
    gev = []
    for e in sorted(events, key=lambda e: e["t"]):
        kw = {k: v for k, v in e.items() if k not in ("t", "st") and not k.startswith("g_")}
        # gesture keys (gesture_dajre.draw; absent = as before) ride on dj.g while the stroke is placed
        dj.g = {k: v for k, v in e.items() if k.startswith("g_")}
        if dj.g:
            gev.append(e)
        STROKES[e["st"]](dj, e["t"], **kw)
    dj.g = {}
    n = int(dur * FS)
    p = dj.p
    if dj.skin_events:
        d = dj.build_drum()
        if p.get("room"):
            d.keep_orders = True
        y = d.render(dur)
        skin = np.pad(y[0][:n], (0, max(0, n - y.shape[1])))
        if p.get("room"):
            skin_room = room_feed(d, dj.a, p["depth"], p.get("open_back"), p.get("ob_fs"), p.get("ob_D"))
            skin_room = np.pad(skin_room[:n], (0, max(0, n - len(skin_room))))
        if p.get("back_g", 0):
            # The def is open at the back: the back of the skin pushes the air the other way, and below ka ~ 1 (about
            # 400 Hz here) that sound bends round the rim and reaches the mic a little later (depth + radius further)
            # and a little weaker. The engine's mic is for a skin set in a wall (baffled), which keeps the slow push of
            # a hand on the skin as a loud 100-200 Hz thump; the real def has none (band-by-time picture: +15-28 dB at
            # 100-160 Hz). Above that the frame and the player's body shadow the back.
            from scipy.signal import butter, sosfiltfilt
            tau = (p["depth"] + dj.a) / C
            k = int(round(tau * FS))
            # (zero phase: the shadowing is a level change, not a delay; a causal filter's own lag turned the
            # subtraction into an addition at the 297 Hz note)
            back = sosfiltfilt(butter(2, p.get("back_fc", 400.0), "low", fs=FS, output="sos"), skin)
            skin = skin - p["back_g"] * np.concatenate([np.zeros(k), back[:len(back) - k]])
        if p.get("open_back"):
            skin = open_back(skin, dj.a, p["depth"], p["mic_deg"], p["mic_R"], p.get("ob_fs"), p.get("ob_D"))
        F, Mc, Ms, hf, cf = _frame_inputs(dj, d, min(n, y.shape[1]))
        F, Mc, Ms = (np.pad(x, (0, n - len(x))) for x in (F, Mc, Ms))
        hf = np.pad(hf, ((0, 0), (0, n - hf.shape[1])))
        dj.stats = d.stats; dj.contact = cf
    else:
        skin = np.zeros(n); F = np.zeros(n); Mc = np.zeros(n); Ms = np.zeros(n); hf = np.zeros((18, n))
    # frame, 4 x 48 kHz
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
            s = (tt >= e["t"]) & (tt < e["t"] + e["dur"])
            u = tt[s] - e["t"]
            win = np.sin(np.pi * u / e["dur"]) ** 0.5
            vel = np.zeros(nn); vel[s] = e["v"] * win * np.sin(2 * np.pi * e["f"] * u)
            Farm += (M + mh) * np.gradient(vel, dt)
        elif e["kind"] == "tap":
            taps.append(e)
    for e in gev:
        if e.get("g_push", 0.0):
            # the holding hand meets the stroke: the frame moves toward the skin side and back, g_push m/s at the
            # stroke, a raised-cosine over 60 ms centred on it
            T = 0.06; s = (tt >= e["t"] - T / 2) & (tt < e["t"] + T / 2)
            vel = np.zeros(nn); vel[s] = e["g_push"] * np.cos(np.pi * (tt[s] - e["t"]) / T) ** 2
            Farm += (M + mh) * np.gradient(vel, dt)
    taps.sort(key=lambda e: e["t"])
    arr = lambda k, tp=float: np.array([e[k] for e in taps], tp) if taps else np.zeros(0, tp)
    oz = np.zeros(nn); oc = np.zeros(nn); osn = np.zeros(nn); otf = np.zeros((max(len(taps), 1), n + 1))
    _frame2(nn, dt, M, I, a, kh, chh, kr, cr, p["hand_th"], mh, ka, ca, up(F), up(Mc), up(Ms), Farm,
            np.array([int(e["t"] / dt) for e in taps], np.int64) if taps else np.zeros(0, np.int64),
            arr("v"), np.cos(arr("th")), np.sin(arr("th")), arr("mass"), arr("K"), arr("alpha"), arr("lam"), oz, oc, osn, otf, OS)
    # the frame's own wood: driven by the skin's pull on the hoop and by fingers on the wood
    wood = np.zeros(n)
    if p.get("shell_on", 1):
        kit.SHELL["dajre"] = dict(p["frame_shell"])
        hfw = hf.copy()
        for k, e in enumerate(taps):
            ft = otf[k, :n]
            hfw[0] += ft / (2 * np.pi * a)
            for m_ in range(1, 9):
                hfw[2 * m_] += ft * np.cos(m_ * e["th"]) / (np.pi * a); hfw[2 * m_ + 1] += ft * np.sin(m_ * e["th"]) / (np.pi * a)
        wood = kit.shell_from(hfw[None], "dajre", [a], seed=11)
    # zils
    z = dj.zils; ZO = p["zos"]; nz = n * ZO; dtz = 1.0 / (FS * ZO)
    edge = np.array([oz + a * (oc * np.cos(th) + osn * np.sin(th)) for th in z["th"]])     # at 4x
    A4 = np.gradient(np.gradient(edge, dt, axis=1), dt, axis=1)
    sa = None
    if p.get("slot_g", 0) and p.get("shell_on", 1):
        sa = slot_acc(hfw, a, z["th"], p["frame_shell"], p["slot_g"])
        A4 = A4 + resample_poly(sa, OS, 1, axis=1)[:, :nn]
    R4c = np.gradient(np.gradient(oc, dt), dt); R4s = np.gradient(np.gradient(osn, dt), dt)
    rep = ZO // OS
    # 60 ms of rest first, so the pairs have settled on their pins (and that settling is not heard)
    npre = int(0.06 * FS * OS)
    A4 = np.pad(A4, ((0, 0), (npre, 0))); R4c = np.pad(R4c, (npre, 0)); R4s = np.pad(R4s, (npre, 0))
    zt = [e for e in gev if "g_ztilt" in e]
    if zt:
        # gesture key g_ztilt: the frame turns in the hand, so gravity along each pin changes from stroke to stroke
        # (each pin its own angle). Gravity along the pin enters the zils' equation as gax; a change of it is the
        # same as a frame acceleration along the pin of -(g sin(tilt_p) - g sin(tilt)). Linear between strokes.
        tz = np.array([e["t"] for e in zt]); tq = (np.arange(A4.shape[1]) - npre) * dt
        for q in range(A4.shape[0]):
            tp = np.radians(p["tilt_deg"] + np.array([e["g_ztilt"][q % len(e["g_ztilt"])] for e in zt]))
            A4[q] += 9.81 * (np.sin(np.radians(p["tilt_deg"])) - np.interp(tq, tz, np.sin(tp)))
    A = np.repeat(A4, rep, axis=1); Rc = np.repeat(R4c, rep); Rs = np.repeat(R4s, rep)
    nz = A.shape[1]; npz = npre * rep
    zb = zil_bodies(dj)
    g = 9.81; tilt = np.radians(p["tilt_deg"])
    hs = p["zstack"]; G = 2 * hs + p["zplay"]; Hd = p["zH"]
    x0 = np.zeros(z["n"])
    for q in range(p["pairs"]):                       # at rest at the back of the slot, the pair nested
        x0[2 * q + 1] = G - Hd; x0[2 * q] = G - Hd
        if p["tilt_deg"] < 0:
            # drum held with its skin leaning down (negative tilt): gravity along the pin lays the nested
            # pair on the skin-side stop, the side a stroke on the skin pushes the frame toward
            x0[2 * q + 1] = Hd; x0[2 * q] = Hd
    rng = np.random.default_rng(dj.seed + 99)
    NR = int(p["nrim"])
    rimphi = (np.arange(NR)[None, :] + rng.uniform(-0.3, 0.3, (p["pairs"], NR))) * 2 * np.pi / NR
    rimoff = np.abs(rng.normal(0, p["rim_wav"], (p["pairs"], NR)))
    m = z["m"]; It = m * p["zb"] ** 2 / 4
    Kp = _hertz_K(p["zR_rim"], D1.BRASS["E"], D1.BRASS["E"]); Kw = _hertz_K(p["zR_apex"], D1.BRASS["E"], p["E_wood"])
    lamp = 3 * (1 - p["e_pair"]) / (2 * p["v_ref"]); lamw = 3 * (1 - p["e_wall"]) / (2 * p["v_ref"])
    kt = sorted([e for e in taps if e.get("pair") is not None], key=lambda e: e["t"])
    kick_i = np.array([int(e["t"] * FS * ZO) + npz for e in kt], np.int64)
    kick_d = np.array([2 * e["pair"] for e in kt], np.int64)
    kick_v = np.array([p.get("jkick", 1.0) * e["v"] * 1.3 * 0.004 / (0.004 + m) for e in kt], float)
    K_ = zb["f"].shape[1]
    fx_i = np.zeros(0, np.int64); fx_n = np.zeros(0, np.int64); fx_d = np.zeros(0, np.int64)
    fx_a = np.zeros(0); fx_sh = np.zeros((0, K_))
    jf = p.get("jforce")
    if jf and kt:
        # p["jforce"] = {"tau": s, "share": x}, absent = the velocity kick, as before. The finger that
        # catches the near disc is a contact, not a jump in speed: it pushes the disc for tau (fingertip and nail on
        # brass, ~0.3 ms) with share x of the finger's momentum, at a point near the disc's rim, so it rings the disc's
        # own low modes (a half-sine of 0.3 ms passes up to ~4 kHz) before the disc ever meets its partner. The real
        # jingle's strongest lines are a cluster at 2.7-3.2 kHz in 5-45 ms (66 jingles of a real def).
        kick_v = np.zeros(len(kt))
        rng_f = np.random.default_rng(dj.seed + 5)
        for _ in range(jf_skip):
            rng_f.uniform(0, 2 * np.pi)
        nfx = max(int(round(jf["tau"] * FS * ZO)), 2)
        fx_i = kick_i.copy(); fx_n = np.full(len(kt), nfx, np.int64); fx_d = kick_d.copy()
        fx_a = np.array([jf["share"] * e.get("jhit", 1.0) * e["mass"] * e["v"] * np.pi / (2 * jf["tau"]) for e in kt])
        fx_sh = np.zeros((len(kt), K_))
        for q, e in enumerate(kt):
            dsc = 2 * e["pair"]; phi = rng_f.uniform(0, 2 * np.pi); rr = jf.get("r", 0.8)
            fx_sh[q] = zb["rim"][dsc] * np.cos(zb["nd"] * (phi - zb["ph0"][dsc])) * rr ** np.maximum(zb["nd"], 1)
    out = np.zeros((z["n"], nz // (ZO // 4) + 1))
    imp = np.zeros((400000, 4))
    wz = 2 * np.pi * zb["f"]
    nimp = _zils2(nz, dtz, A, Rc, Rs, g * np.sin(tilt), p["zfric"] * g * np.cos(tilt), m, It, 2 * np.pi * p["tilt_f"], p["tilt_max"],
                  G, Hd, rimphi, rimoff, Kp, lamp, Kw, lamw, wz, zb["s"], zb["nd"], zb["ph0"], zb["rim"], zb["apex"], x0,
                  kick_i, kick_d, kick_v, ZO // 4, out, imp, fx_i, fx_n, fx_d, fx_a, fx_sh)
    R = p["mic_R"]; S = np.pi * p["zb"] ** 2
    jing = np.zeros(n)
    for i in range(z["n"]):
        dist = np.hypot(R, dj.a * 0.9)
        delay = int(round((dist - R) / C * FS))
        o4 = out[i, npz // (ZO // 4):][:n * 4]
        yi = RHO * p["zeta_rad"] * S / (2 * np.pi * dist) * resample_poly(o4, 1, 4)[:n]
        jing[delay:] += yi[:n - delay]
    res = skin + wood + jing
    zd = [e for e in gev if "g_dist" in e]
    if zd:
        # gesture key g_dist: the frame travels in the hand, so its distance to the close mic changes (1/R for the
        # direct sound; the room's diffuse field does not depend on it, LAST["room"] is left alone)
        R0 = p["mic_R"]; tq = np.arange(n) / FS
        res = res * (R0 / (R0 + np.interp(tq, [e["t"] for e in zd], [e["g_dist"] for e in zd])))
    LAST["room"] = (skin_room + wood + jing) if (p.get("room") and dj.skin_events) else None
    if parts:
        im = imp[:nimp].copy(); im = im[im[:, 0] >= npz]; im[:, 0] -= npz
        return res, dict(skin=skin, wood=wood, jing=jing, F=F, imp=im, dj=dj, edge=edge[:, ::OS], sa=sa)
    return res
