"""The instruments, as physical objects. Numbers are dimensions and materials, not synth settings.
DEFAULT holds the starting guesses; data/params.json (fitted to measured real drums) overrides them."""
import copy, json, os
import numpy as np
import numba as nb
from scipy.optimize import brentq
from scipy.signal import butter, sosfilt
from .drum import Drum, make_head, stick, lumped, RHO, C
from .plate import Plate

DEFAULT = dict(
    tapan=dict(
        a=0.26, depth=0.36, mic_deg=30.0, air_fmax=1600.0, air_Q=40.0, low_ftop=4000.0, low_cap=130,
        low=dict(sigma=0.46, f01=70.0, Eh=8e4, t60_lo=0.9, t60_hi=0.12, f_hi=1500.0, dexp=1.0, rough=0.0),
        high=dict(sigma=0.30, f01=170.0, Eh=8e4, t60_lo=0.7, t60_hi=0.10, f_hi=2500.0, dexp=1.0, rough=0.0),
        kukuda=dict(L=0.38, d=0.022, tip_mass=0.03, rc=0.022, K=2.0e6, alpha=1.5, lam=0.25, r=0.1),
        prachka=dict(L=0.45, d=0.0045, K=5.0e5, alpha=1.5, lam=0.15, tilt=0.03, r0=0.45, reach=0.14)),
    darabuka=dict(
        a=0.11, sigma=0.262, f11=628.0, f0=131.0, V=0.0045, neck_r=0.05, Q=60.0, Eh=6.6e5,
        t60_lo=0.6, t60_hi=0.16, f_hi=6000.0, mic_deg=35.0,
        doum=dict(mass=0.04, K=5.0e5, alpha=1.8, lam=0.8, rc=0.022, r=0.28),
        tek=dict(mass=0.0035, K=2.0e6, alpha=1.6, lam=0.15, rc=0.006, r=0.93),
        slap=dict(mass=0.03, K=1.5e6, alpha=1.8, lam=2.5, rc=0.012, hold=6.0, hold_s=0.09, r=0.47)))


# The shells. A struck skin pulls on its hoop, and the hoop shakes the wall of the drum: a few hundred wall modes that
# ring for tens of ms. Their number per Hz, how fast they die and where each family starts follow from the wall
# (area, thickness, material); the single frequencies are drawn at random with that density, not solved. `gain` is
# the one free number (how much of the hoop force ends up bending the wall); it is set against real strokes.
SHELL = dict(
    tapan=dict(area=2 * np.pi * 0.26 * 0.36, h=0.008, cL=3500.0, rho=650.0, eta=0.03, R=0.45, gain=1.0, f0=2143.0, f1=1000.0, stiff=1.5, fmin=450.0),
    darabuka=dict(area=0.13, h=0.003, cL=5100.0, rho=2700.0, eta=0.006, R=0.3, gain=1.0, f0=2500.0, f1=1200.0, stiff=1.0, fmin=600.0))
ME = 8


def shell_ir(name, a, seed, fs=48000, dur=0.7, fmax=11000.0, wseed=0, hoop=True):
    """impulse responses [2 (ME + 1), n]: sound pressure at the mic per N/m of hoop force with m waves round the rim"""
    sp = dict(SHELL[name]); sp.update(P.get(name, {}).get("shell", {}))
    rng = np.random.default_rng(seed); wrng = np.random.default_rng(seed + 7919 * (wseed + 1))     # which modes; how each reaches this mic
    n = int(dur * fs); w = 2 * np.pi * np.fft.rfftfreq(2 * n, 1 / fs)
    NE = 2 * (ME + 1)
    dens = sp["area"] * np.sqrt(3) / (sp["h"] * sp["cL"]) / NE              # modes per Hz in each family
    Mm = sp["rho"] * sp["area"] * sp["h"] / 4                                # modal mass
    fcoin = C ** 2 / (1.8 * sp["h"] * sp["cL"])                              # above this the wall radiates fully
    base = sp["h"] * sp["cL"] / (a * a * 2 * np.pi * np.sqrt(12))
    out = np.zeros((NE, n))
    for m in range(ME + 1):
        cut = sp["f0"] if m == 0 else sp["f1"] if m == 1 else sp["stiff"] * base * m * (m * m - 1) / np.sqrt(m * m + 1)
        # Below fmin the wall is left as the rigid support the skins were worked out on: a wall mode that happens to
        # sit on one of the strong low skin notes would be driven with nothing pushing back, and ring like a gong.
        cut = max(cut, sp["fmin"])
        for part in range(2):
            if m == 0 and part == 1:
                continue
            k = int((fmax - cut) * dens) + 1
            f = cut + (np.arange(k) + rng.uniform(0.15, 0.85, k)) / dens
            f = f[f < fmax]
            Q = (2 if m == 0 else 1) * np.pi * a                             # N/m round the rim -> force on the mode
            g = sp["gain"] * RHO / (2 * np.pi * sp["R"]) * sp["area"] * 0.3 * np.sqrt(np.minimum(f / fcoin, 1.0)) * wrng.normal(0, 1, len(f)) * Q / Mm
            Hh = np.zeros(len(w), complex)
            # optional "eta_exp": the wall's loss falls with frequency, eta(f) = eta (f / 500 Hz)^-eta_exp. On
            # the real goblet the 435-700 Hz wall lines ring 0.3 s (eta 0.015) and the top above 6 kHz still rings
            # ~0.1 s (eta ~0.003): the hand and thigh holding the drum damp its slow bending more than its fast ripples,
            # and above coincidence a thin metal wall loses little. 0 = one eta for all, as before.
            eta_f = sp["eta"] * (f / 500.0) ** (-sp.get("eta_exp", 0.0))
            for fn, gn, en in zip(f, g, eta_f):
                wn = 2 * np.pi * fn
                Hh += gn * (-w * w) / (wn * wn - w * w + 1j * en * wn * w)
            for li, (fn, t60) in enumerate(sp.get("lines", [])):
                # optional "lines": wall notes read off the real drum ([Hz, T60 s]; 435-700 Hz lines that sit
                # at the same level after doum, tek and slap). Each is one wall mode, driven by the hoop's pull with li
                # mod (ME + 1) waves round the rim (cos part), at the same strength per unit mass as the drawn ones.
                if li % (ME + 1) != m or part != 0:
                    continue
                wn = 2 * np.pi * fn; en = 2.2 / (t60 * fn)
                gn = sp.get("lines_gain", 1.0) * sp["gain"] * RHO / (2 * np.pi * sp["R"]) * sp["area"] * 0.3 * np.sqrt(min(fn / fcoin, 1.0)) * (1 if li % 2 else -1) * Q / Mm
                Hh += gn * (-w * w) / (wn * wn - w * w + 1j * en * wn * w)
            s_h = 1j * w / (2 * np.pi * sp.get("f_hoop", 2000.0)); s_m = 1j * w / (2 * np.pi * sp["fmin"])
            if hoop:
                Hh *= 1 / (1 + s_h) ** 2             # the hoop is heavy: it passes less of the fast shaking on
            Hh *= s_m ** 2 / (1 + s_m) ** 2          # and nothing of the slow pushing (both written as real, causal filters)
            out[2 * m + part] = np.fft.irfft(Hh)[:n]
    win = np.hanning(2 * n)[n:]
    out = out * win
    return out - win * (out.sum(1) / win.sum())[:, None]          # a steady push on the hoop makes no sound


_IR = {}


def wall_back(head, name, a, seed, fmax=11000.0):
    """Optional `<name>.shell.back`, absent or 0 = as before. The wall pushes back on the skin.
    kit.shell_ir is one-way: a skin partial that happens to sit on a wall mode with the same number of waves round the
    rim keeps driving it for as long as the skin rings (1-1.5 s at 0.5-1.5 kHz on the bass skin), and the wall rings
    with it at full resonance: on the beater the 500 Hz / 1 kHz tail share swings from -11 to -24 dB / -16 to -23 dB
    with nothing but the random draw of wall modes. On a real drum that partial pays for what it gives
    the wall: the power its rim force puts into the wall modes, P = |F|^2 Re Y_wall / 2, is taken off the skin mode.
    Re Y from the same wall modes kit.shell_ir draws for this head (same seed, same order), each a transverse edge
    load on a wall mode of modal mass rho area h / 4 with unit shape at the rim; F = the mode's rim pull projected on
    cos / sin (m theta), as Drum.hoop records it. `back` scales it (1 = this estimate). Adds to the head's loss."""
    sp = dict(SHELL[name]); sp.update(P.get(name, {}).get("shell", {}))
    bk = sp.get("back", 0.0)
    if not bk:
        return head
    from scipy.special import jv
    rng = np.random.default_rng(seed)
    NE = 2 * (ME + 1)
    dens = sp["area"] * np.sqrt(3) / (sp["h"] * sp["cL"]) / NE
    Mm = sp["rho"] * sp["area"] * sp["h"] / 4
    base = sp["h"] * sp["cL"] / (a * a * 2 * np.pi * np.sqrt(12))
    fam = {}
    for m in range(ME + 1):                       # the same draws, in the same order, as shell_ir
        cut = sp["f0"] if m == 0 else sp["f1"] if m == 1 else sp["stiff"] * base * m * (m * m - 1) / np.sqrt(m * m + 1)
        cut = max(cut, sp["fmin"])
        for part in range(2):
            if m == 0 and part == 1:
                continue
            k = int((fmax - cut) * dens) + 1
            f = cut + (np.arange(k) + rng.uniform(0.15, 0.85, k)) / dens
            fam[(m, part)] = f[f < fmax]
    A = head["T"] * head["kk"] * jv(head["m"] + 1, head["j"])
    add = np.zeros(len(head["m"]))
    for k in np.where(head["m"] <= ME)[0]:
        m = int(head["m"][k]); w = 2 * np.pi * head["f"][k]
        if head["f"][k] < 0.5 * sp["fmin"]:
            continue
        def reY(fn):
            wn = 2 * np.pi * fn; en = sp["eta"] * (fn / 500.0) ** (-sp.get("eta_exp", 0.0))
            return np.sum(en * wn * w * w / ((wn * wn - w * w) ** 2 + (en * wn * w) ** 2)) / Mm
        if m == 0:
            G2 = (2 * np.pi * a * A[k]) ** 2 * reY(fam[(0, 0)])
        else:
            c, s = np.cos(m * head["phi"][k]), np.sin(m * head["phi"][k])
            if head["ori"][k] == 1:
                c, s = -s, c
            G2 = (np.pi * a * A[k]) ** 2 * (c * c * reY(fam[(m, 0)]) + s * s * reY(fam[(m, 1)]))
        # the same path the wall's sound takes in shell_ir: through the heavy hoop (2-pole low-pass at f_hoop) and
        # nothing of the slow push (2-pole high-pass at fmin), as power
        fr = head["f"][k]
        tr = (1.0 / (1.0 + (fr / sp.get("f_hoop", 2000.0)) ** 2)) ** 2 * ((fr / sp["fmin"]) ** 2 / (1.0 + (fr / sp["fmin"]) ** 2)) ** 2
        add[k] = bk * tr * G2 / (2 * head["M"][k] * w * w)
    head["damp"] = head["damp"] + add; head["damp_mat"] = head["damp_mat"] + add
    head["wall_back"] = add
    return head


@nb.njit(cache=True)
def _rattle_run(acc, dt, m, P0, K, al, lam, gap0):
    """a loose hard part (mass m) on a seat that shakes with acceleration acc(t); P0 presses it onto the seat
    (rope tension, its own spring); contact is Hertz K x^al (1 + lam x'). Returns the contact force on the seat."""
    n = len(acc); F = np.zeros(n)
    x = gap0; v = 0.0            # height of the part over its seat (m), seat frame; starts at rest on it
    for i in range(n):
        f = 0.0
        if x < 0.0:
            f = K * (-x) ** al * (1.0 - lam * v)
            if f < 0.0:
                f = 0.0
        a = (f - P0) / m - acc[i]
        v += dt * a
        x += dt * v
        F[i] = f
    return F


def rattle_force(hf, radii, fs=48000):
    """The rattle (`tapan.rattle`; absent or mass 0 = off, as before). Measured on studio strokes of two real
    drums: after a beater hit the top end comes back once per period of the low note, as clicks 0.3 ms wide and up
    to 28 dB over their surroundings above 3 kHz, at one phase of the bass, for 150 ms and more, some periods missed.
    0.3 ms is too short for anything soft on a skin (a switch lying on the head was tried: its touches last 1-10 ms):
    it is hard on hard, a loose part of the drum's hardware (a rope ring, a hoop that sits loose on the shell, a
    tuning toggle). Its seat is shaken by the pull of the beater skin on its hoop (m = 0 part, the low note); when
    the seat falls away faster than the press P0 can bring the part along, it lifts and lands again. Returns the
    contact force as hoop force by waves round the rim [2 (ME + 1), n] at the part's place, N/m."""
    rp = P["tapan"].get("rattle")
    if not rp or rp.get("m", 0.0) <= 0.0:
        return None
    a = radii[0]; os_ = int(rp.get("os", 8))
    F0 = hf[0, 0].astype(np.float64) * 2 * np.pi * a                   # total pull of the beater skin on its hoop, N
    # the hoop (and what moves with it), kg; a drum built bigger (kit.tapan(scale=)) has a hoop bigger in every
    # dimension, so its mass goes with the cube of the size; the loose part itself stays the same piece of hardware
    Mh = rp["M"] * (a / P["tapan"]["a"]) ** 3
    acc = rp.get("dir", 1.0) * F0 / Mh
    acc = np.repeat(acc, os_)
    Fc = _rattle_run(acc, 1.0 / (fs * os_), rp["m"], rp["P0"], rp["K"], rp.get("al", 1.5), rp.get("lam", 0.3), -(rp["P0"] / rp["K"]) ** (1.0 / rp.get("al", 1.5)))
    Fc = Fc.reshape(-1, os_).mean(1)
    Fc = Fc - rp["P0"]                                                  # the steady press makes no sound
    th = rp.get("th", 0.7)
    out = np.zeros((2 * (ME + 1), len(Fc)))
    out[0] = Fc / (2 * np.pi * a)
    for mm in range(1, ME + 1):
        out[2 * mm] = Fc * np.cos(mm * th) / (np.pi * a); out[2 * mm + 1] = Fc * np.sin(mm * th) / (np.pi * a)
    return out


def shell_from(hf, name, radii, seed=5, fs=48000, mic=0):
    """the same from saved hoop forces [skin, 2m (+1), time], so the wall can be changed without playing the drum again"""
    from scipy.signal import fftconvolve
    y = np.zeros(hf.shape[2])
    if name == "tapan":
        rf = rattle_force(hf, radii, fs)
        if rf is not None:
            # the loose part knocks on the wall itself, not through the heavy hoop: no hoop filter on its way
            key = (name, "rattle", seed, mic, round(float(radii[0]), 4), json.dumps(P.get(name, {}).get("shell", {}), sort_keys=True))
            if key not in _IR:
                _IR[key] = shell_ir(name, radii[0], seed * 100 + 50, fs, wseed=mic, hoop=False)
            ir = _IR[key]; g = P["tapan"]["rattle"].get("gain", 1.0)
            if g:
                for c in range(rf.shape[0]):
                    y += g * fftconvolve(rf[c], ir[c])[:len(y)]
            dg = P["tapan"]["rattle"].get("direct", 0.0)
            if dg:
                # optional `rattle.direct`, absent or 0 = as before: the loose part's own click. A small
                # hard body knocked by a force F radiates as a force dipole, p = (dF/dt) cos(angle) / (4 pi c r): one
                # pulse as short as the contact (0.1-0.3 ms for 0.5 g on hard seat), no ringing after it. Measured:
                # the real clicks are 0.3-0.45 ms wide; heard through the wooden wall's modes (eta 0.03) they come out
                # 0.5-1.4 ms wide. `direct` = cos(angle) x share; the mic on the other skin is 0.36 m further off.
                Fc = rf[0] * (2 * np.pi * radii[0])
                r_ = 0.4 if mic == 0 else 0.4 + P["tapan"]["depth"]
                y += dg * np.gradient(Fc) * fs / (4 * np.pi * C * r_)
    for h in range(hf.shape[0]):
        key = (name, h, seed, mic, round(float(radii[h]), 4), json.dumps(P.get(name, {}).get("shell", {}), sort_keys=True))
        if key not in _IR:
            _IR[key] = shell_ir(name, radii[h], seed * 100 + h, fs, wseed=mic)
        ir = _IR[key]
        for c in range(hf.shape[1]):
            if np.any(hf[h, c]):
                y += fftconvolve(hf[h, c].astype(np.float64), ir[c])[:len(y)]
    return y


_HI = {}


def skin_hi_from(cf, name="darabuka", radius=None, T=None, sigma=None, fs=48000, seed=11, pre=0, n_full=None):
    """Optional `darabuka.hi`, absent or gain 0 = off, as before. What carries a real tarabuka stroke's
    top end after the touch, measured on a real drum: 3-12 kHz comes up 1-3 ms after
    the touch (the first millisecond is 13 dB under it), then dies as one plain exponential (T60 0.12-0.19 s, a
    straight line in dB within 3.4-3.8 dB, crest 4.4 = Gaussian), with no rattle at the bass or tek period (envelope
    modulation 3-4 dB over its floor), and its fine spectral structure differs from stroke to stroke (correlation
    0.04-0.10 in 6-12 kHz): a dense cloud of overlapping modes, not the sparse lines of a metal wall. A 0.19 mm skin
    at this tension has 0.2-0.9 modes per Hz at 3-14 kHz with T60 0.17 s, i.e. 5-10 modes inside each one's width.
    What drives them: the fingertip is not smooth. Its ridges grip and let go as the contact patch grows and shrinks,
    a force that flickers in the kHz range with an amplitude that follows how fast the patch changes (zero at the
    first touch, so no click). That force is small next to the stroke itself, so its effect on the skin is worked out
    linearly here, outside the solver, on the skin's modes above f_lo drawn at random with the membrane's modal
    density and the measured T60 (as kit.SHELL does for the wall).
    cf: contact force on the skin [n] (N, Drum.contact_force[0]). Returns sound at the mic.
    pre, n_full: for a render that starts `pre` samples into the piece, the flicker is drawn over the whole piece's
    `n_full` samples (as a render from the start would draw it) and the part after `pre` is returned."""
    p = P[name].get("hi")
    if not p or p.get("gain", 0.0) <= 0.0:
        return np.zeros(len(cf))
    a = radius if radius is not None else P[name]["a"]
    A = np.pi * a * a
    c = np.sqrt(T / sigma) if T is not None else p.get("c", 62.0)        # wave speed on the bare skin, m/s
    f_lo, f_hi, t60 = p.get("f_lo", 2000.0), p.get("f_hi", 14000.0), p.get("t60", 0.17)
    key = (name, round(A, 6), round(c, 2), f_lo, f_hi, t60, seed, p.get("max_modes"))
    if key not in _HI:
        rng = np.random.default_rng(seed)
        n = int(0.8 * fs); w = 2 * np.pi * np.fft.rfftfreq(2 * n, 1 / fs)
        # modes per Hz of a membrane: dN/df = 2 pi A f / c^2 (both orientations); draw them one by one at that density
        # `max_modes`, absent = all of them, as before: a big slack skin has several modes per Hz up there
        # (85 000 on the tapan's bass skin from 2 to 12 kHz); once many overlap inside each one's width the sum is
        # the same noise-like cloud with far fewer, so draw them thinner (the energy is set to 1 below either way)
        thin = min(1.0, p.get("max_modes", 1e12) / max(np.pi * A * (f_hi ** 2 - f_lo ** 2) / (c * c), 1.0))
        fs_ = []; f = f_lo
        while f < f_hi:
            f += rng.exponential(c * c / (2 * np.pi * A * f) / thin); fs_.append(f)
        fk = np.array(fs_[:-1]); g = rng.normal(0, 1, len(fk))           # each mode's shape at the touch x at the mic
        sig = 6.91 / t60
        H = np.zeros(len(w), complex)
        for i in range(0, len(fk), 400):
            wk = 2 * np.pi * fk[i:i + 400, None]
            H += (g[i:i + 400, None] * (-w[None, :] ** 2) / (wk * wk - w[None, :] ** 2 + 2j * sig * w[None, :])).sum(0)
        h = np.fft.irfft(H)[:n] * np.hanning(2 * n)[n:]
        h /= np.sqrt(np.sum(h ** 2) / fs)                                  # unit energy: `gain` carries skin, mic, radiation
        _HI[key] = h
    h = _HI[key]
    from scipy.signal import fftconvolve, butter, sosfilt
    cf = np.asarray(cf, np.float64)
    if pre or n_full is not None:
        n_own = len(cf)
        full = np.zeros(n_full if n_full is not None else pre + n_own)
        m = min(n_own, len(full) - pre)
        full[pre:pre + m] = cf[:m]
        out = skin_hi_from(full, name, radius, T, sigma, fs, seed)[pre:pre + n_own]
        return np.pad(out, (0, n_own - len(out)))
    # how fast the patch changes, per ms (loading weighted by `load`, letting go by 1)
    dF = np.gradient(cf) * fs * 1e-3
    rate = np.where(dF < 0, -dF, p.get("load", 0.3) * dF)
    rate = sosfilt(butter(1, p.get("rate_hz", 2000.0), fs=fs, output="sos"), rate)
    nz = np.random.default_rng(seed + 1 + int(np.argmax(cf > 0))).normal(0, 1, len(cf))
    # the flicker is not white: ridges (0.4-0.5 mm apart) on a patch edge that moves smoothly give less force the
    # faster the flicker; `tilt` dB per octave of force amplitude above f_lo
    Z = np.fft.rfft(nz); fz = np.maximum(np.fft.rfftfreq(len(nz), 1 / fs), 1.0)
    Z *= np.where(fz < f_lo * 0.7, 0.0, (np.maximum(fz, f_lo) / f_lo) ** (p.get("tilt", -9.0) / 6.02)) * (fz < min(f_hi * 1.2, 0.45 * fs))
    nz = np.fft.irfft(Z, len(nz))
    Fr = p.get("rough", 1.0) * rate * nz / np.sqrt(np.mean(nz ** 2))
    return p["gain"] * 1e-3 * fftconvolve(Fr, h)[:len(cf)]


def skin_hi(d, name="darabuka"):
    """for the tapan's `tapan.hi` this is the bass skin under the beater's knob, heard by the bass-side mic"""
    h = d.heads[0]
    return skin_hi_from(d.contact_force[0], name, h["a"], h["T"], h["sigma"], d.fs)


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


_PF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "params.json")
_PF = os.environ.get("KIT_PARAMS", _PF)          # evaluate another parameter file without touching data/params.json
P = _merge(copy.deepcopy(DEFAULT), json.load(open(_PF)) if os.path.exists(_PF) else {})


def _head(h, a, seed, ftop, cap, scale=1.0):
    f01 = h["f01"] / scale
    return make_head(a, sigma=h["sigma"], f01_vac=f01, Eh=h["Eh"], jmax=min(cap, 2.405 * ftop / f01), t60_lo=h["t60_lo"] * scale,
                     t60_hi=h["t60_hi"], f_hi=h["f_hi"], seed=seed, wet_sides=1, dexp=h.get("dexp", 1.0), rough=h.get("rough", 0.0))


_CLOSE = {}


def _close_weights(d, head, off, height, phi, nr=128, nth=512):
    """Drum.mic_close's weights (Rayleigh integral over the skin, travel-time differences ignored, same level as the
    far mic for the first round mode), done with the angle sum as an FFT so 18 000 tapan modes take a second, not
    three minutes."""
    from scipy.special import jv
    h = d.heads[head]; a = h["a"]
    r = (np.arange(nr) + 0.5) / nr * a; th = (np.arange(nth) + 0.5) / nth * 2 * np.pi
    Rg, Tg = np.meshgrid(r, th, indexing="ij")
    dist = np.sqrt((Rg * np.cos(Tg) - off * np.cos(phi)) ** 2 + (Rg * np.sin(Tg) - off * np.sin(phi)) ** 2 + height ** 2)
    g = Rg / dist * (a / nr) * (2 * np.pi / nth)
    G = np.conj(np.fft.rfft(g, axis=1)) * np.exp(1j * np.arange(nth // 2 + 1) * th[0])[None, :]   # sum g e^{+i m th}
    m = h["m"]; w = np.zeros(len(m))
    for mm in np.unique(m):
        ks = np.where(m == mm)[0]
        z = (jv(mm, h["kk"][ks, None] * r[None, :]) * G[None, :, mm]).sum(1) * np.exp(-1j * mm * h["phi"][ks])
        w[ks] = np.where(h["ori"][ks] == 0, z.real, z.imag)
    w *= d.shead[head] * RHO / (2 * np.pi)
    k0 = int(np.where(m == 0)[0][0])
    return w * d.mics[head][k0] / w[k0]


def tapan(fs=48000, os=4, air=True, scale=1.0):
    """Macedonian tapan: 52 cm shell, 36 cm deep, two goatskin heads. Thick low head for the kukuda (heavy beater),
    thin high head for the prachka (switch). scale > 1 builds the same drum bigger (same skins, same tension)."""
    p = P["tapan"]
    a = p["a"] * scale; L = p["depth"] * scale
    low = _head(p["low"], a, 11, p.get("low_ftop", 4000.0), p.get("low_cap", 130), scale)
    # optional `high_cap`, default 170 as before: the switch skin's modes stop at Bessel zero 170, i.e.
    # about 6.5 kHz on this skin, where a real switch stroke still has its 8-13 kHz crack and ring.
    high = _head(p["high"], a, 12, p.get("high_ftop", 9000.0), p.get("high_cap", 170), scale)
    # optional `shell.back`: the wall takes its energy from the skin partials that drive it; the wall
    # modes are the ones shell_from draws for each head (seed 5 x 100 + head, as everywhere the tapan's shell is heard)
    low = wall_back(low, "tapan", a, 500); high = wall_back(high, "tapan", a, 501)
    d = Drum([(low, -1.0), (high, +1.0)], volume=np.pi * a * a * L,
             cavity=dict(a=a, L=L, fmax=p["air_fmax"] / scale, Q=p["air_Q"]) if air else None, free=8, fs=fs, os=os,
             leak=p.get("leak"))          # air escaping through the lapped heads (Drum.__init__); absent = airtight
    d.mic(0, p["mic_deg"], 0.7); d.mic(1, p["mic_deg"], 2.1)
    if p.get("close"):
        # The two mics are 40 cm from skins 52 cm across: that is not far field. Close to the skin the modes with
        # waves round the rim (m >= 1, the low mids a beater sets ringing) are heard; the far-field formula cancels
        # them almost completely. `close` = dict(h=height over the skin, off=from the centre, m), absent = as before.
        c = p["close"]
        for hd, ph in ((0, 0.7), (1, 2.1)) if c.get("both", 1) else ((0, 0.7),):
            key = json.dumps([hd, scale, c, p["low"], p["high"], p.get("low_ftop"), p.get("low_cap"), p["mic_deg"]], sort_keys=True)
            if key not in _CLOSE:
                _CLOSE[key] = _close_weights(d, hd, c.get("off", 0.1), c.get("h", 0.4), ph)
            d.mics[hd] = _CLOSE[key].copy(); d.close = getattr(d, "close", set()) | {hd}
    d.far = dict(gain=0.4 / (0.4 + L + a), delay=(L + a) / C)
    d.hoop(ME)
    return d


def two_mics(d, y, fs=48000):
    """One mic per skin, 40 cm out. Each also hears the other skin: later (the way round the shell), quieter (further)
    and without its top (the shell is in the way above a few hundred Hz). Returns (bass-side mic, switch-side mic)."""
    n = int(round(d.far["delay"] * fs))
    sos = butter(1, 400.0, "low", fs=fs, output="sos")
    def far(x):
        return d.far["gain"] * np.concatenate([np.zeros(n), sosfilt(sos, x)[:len(x) - n]])
    st = getattr(d, "stick_sound", None)          # each stick is heard by the mic on its own side, 40 cm away
    sa, sb = (st[0] / 0.4, st[1] / 0.4) if st is not None and P["tapan"].get("stick_sound", 1) else (0.0, 0.0)
    if P["tapan"].get("stick_dir") and st is not None:
        # optional `stick_dir`, absent = as before: the stick as heard from straight in front of its skin, wherever
        # the mic stands. A stick swung at a skin shakes along the skin's axis and pushes the air that way, none to
        # the side (a dipole), so a mic `mic_deg` off the axis hears the cosine of that angle and an edge-on mic hears
        # next to nothing of it. Left at full for an edge-on mic, the knob's stop on landing is a tick of a tenth of
        # a millisecond at 5 to 20 kHz on every mallet stroke.
        kd = float(np.cos(np.radians(P["tapan"]["mic_deg"])))
        sa, sb = sa * kd, sb * kd
    # `tapan.hi`, absent = off: the bass skin's ripples above its modelled modes, set going by the knob's
    # rough wood as it sinks in and lets go (skin_hi_from). Heard by the bass-side mic.
    hi = skin_hi(d, "tapan")[:y.shape[1]] if P["tapan"].get("hi") and getattr(d, "contact_force", None) is not None else 0.0
    return y[0] + far(y[1]) + sa + skin_top(d, 0, fs) + hi, y[1] + far(y[0]) + sb


def skin_top(d, head, fs=48000, R=0.4):
    """What the skin does above its last modelled ripple. Up there a hit never reaches the hoop and back before it has
    died, so the skin answers as if it had no edge, and a skin without an edge moves air in step with the force on
    it: volume acceleration = force / (mass per area). The contact force is known; this is its part above the top
    of the modelled modes, as the mic in front of the skin hears it."""
    p = P["tapan"]; h = d.heads[head]
    ftop = p.get("low_ftop", 4000.0) if head == 0 else 9000.0
    if not p.get("skin_top", 1) or ftop >= 0.4 * fs:
        return 0.0
    sos = butter(4, ftop, "high", fs=fs, output="sos")
    return d.shead[head] * RHO / (2 * np.pi * R * h["sigma"]) * sosfilt(sos, d.contact_force[head])


def mono(d, y, fs=48000):
    """both mics to one channel the way an engineer does it: the second mic's polarity flipped. The deep note moves the
    two skins in opposite senses as seen from outside, so a straight sum cancels part of it (4 dB at 40-90 Hz, measured)."""
    a, b = two_mics(d, y, fs)
    return a - b


def kukuda(d, t, v, r=None, th=0.0, press=0.0, press_s=0.0, rest_s=None, lift_mul=None, rc_mul=None):
    """heavy beater on the low head, a little off centre: a beech rod with a knob, swung from the hand.
    press (N) for press_s seconds leaves it on the skin: the choked, dead stroke. rest_s: see rest_switch()"""
    k = P["tapan"]["kukuda"]
    x = k["L"] - 0.015
    if k.get("lift", 0.0) and not press:
        # An open stroke: the hand is already taking the beater back when it lands (the wrist turns before
        # the hit), a pull of `lift` N per m/s of stroke speed for `lift_s` seconds from the touch. Without it a heavy
        # beater rides the slack skin for 25 ms, longer than one swing of the low note, and stops the note it started
        # (measured: the note after a hit at 8 m/s was no louder than after one at 4). press > 0 is the dead
        # stroke.
        press, press_s = -k["lift"] * v, k.get("lift_s", 0.04)
        if lift_mul is not None:          # grip, from stroke to stroke (gesture_tapan); None = as before
            press = press * lift_mul
    kw = dict(tip_speed=v, tip_mass=k["tip_mass"], nb=6, K=k["K"], alpha=k["alpha"], lam=k["lam"], t60=0.03, hold=press, hold_s=press_s,
              rough=k.get("rough", 0.0), rough_hz=k.get("rough_hz", 5000.0), sound=k.get("sound", 1.0))
    pos = (k["r"] if r is None else r, th)
    if k.get("tip_rc", 0):
        # The knob is round: it meets the skin at a point and the touching patch grows as it sinks in. Two patches
        # stand in for that: a small one that lands first and the full one `tip_gap` metres later. The small patch is
        # what kicks the skin's fine ripples (the knock); a single big patch landing flat at once cannot.
        st = stick(k["L"], k["d"], 1.3e10, 720.0, xs=[x, x], gap=[0.0, k.get("tip_gap", 3e-4)], **kw)
        d.strike(t, 0, st, [pos, pos], rc=[k["tip_rc"], k["rc"]])
    else:
        st = stick(k["L"], k["d"], 1.3e10, 720.0, xs=[x], **kw)
        # rc_mul, None = as before: the knob is not a perfect ball; at another angle another part of it lands
        d.strike(t, 0, st, [pos], rc=k["rc"] if rc_mul is None else k["rc"] * rc_mul)
    rest_switch(d, t, rest_s)


def rest_switch(d, t, dur=None):
    """The switch lying on its head while the beater plays (`tapan.rest`; absent or press 0 = off, as before).
    The thin stick rests on the high skin, held down at the hand with `press` N at the tip. The beater sets the whole
    drum swinging on its low note; once the skin's acceleration is more than the held stick can follow, the skin
    throws it up and it lands again, once per period, while the low note is strong enough: short broadband clicks
    every ~19 ms for 100+ ms. Measured on studio strokes of a real drum: clicks 0.3 ms wide, 15-28 dB over their
    surroundings above 3 kHz, at one phase of the bass, some periods skipped. dur: how long it lies there (s);
    None = `s` from the params, 0 = not this time (the switch is busy)."""
    rs = P["tapan"].get("rest")
    if not rs or rs.get("press", 0.0) <= 0.0 or dur == 0:
        return
    k = P["tapan"]["prachka"]
    L = k["L"]
    xs = L - np.linspace(rs.get("reach", k["reach"]), 0.0, 8)
    st = stick(L, k["d"], 1.2e10, 700.0, xs=xs, tip_speed=rs.get("v", 0.02), tilt=rs.get("tilt", k["tilt"]), nb=12, K=k["K"],
               alpha=k["alpha"], lam=k["lam"], t60=0.06, hold=rs["press"], hold_s=rs.get("s", 0.4) if dur is None else dur)
    a = d.heads[1]["a"]; r0 = rs.get("r0", k["r0"])
    d.strike(t, 1, st, [(min(r0 + (L - x) / a, 0.985), rs.get("th", 1.2)) for x in xs], rc=max(k["d"], 0.004))


def prachka(d, t, v, r0=None, th=1.2, tilt=None, press=0.0, press_s=0.0, reach=None):
    """thin switch on the high head: cornel wood, hinged at the hand. Its last `reach` metres can touch the skin, tip
    towards the centre. tilt > 0 lands tip first and the contact runs out towards the hoop; press keeps it down
    (N at the tip) so it buzzes."""
    k = P["tapan"]["prachka"]
    L = k["L"]
    a = d.heads[1]["a"]
    r0 = k["r0"] if r0 is None else r0
    # optional `npts`, default 8 as before: how many points along the switch's last `reach` metres can
    # touch. A switch that lands across most of the head needs them closer than the skin's shortest ripple it drives.
    # reach, None = as before: how much of the stick's length lands this time (tilt in the player's hand)
    xs = L - np.linspace(k["reach"] if reach is None else reach, 0.0, int(k.get("npts", 8)))
    rigid = None
    if k.get("hoop", 0):
        # optional `hoop`: a switch laid across the head reaches past the skin's edge; the part over the
        # hoop lands on wood (rigid, its force goes nowhere into the skin) instead of being squeezed onto r = 0.985.
        rigid = [(r0 + (L - x) / a) > 0.985 for x in xs]
    st = stick(L, k["d"], 1.2e10, 700.0, xs=xs, tip_speed=v, tilt=k["tilt"] if tilt is None else tilt, nb=12, K=k["K"],
               alpha=k["alpha"], lam=k["lam"], t60=0.06, hold=press, hold_s=press_s, rough=k.get("rough", 0.0), rough_hz=k.get("rough_hz", 8000.0),
               rigid=rigid)
    pts = [(min(r0 + (L - x) / a, 0.985), th) for x in xs]
    # optional `rc`: half-width of the strip where the round rod presses into the skin, ~sqrt(2 R depth)
    # = 1-2 mm for a 4.5 mm rod. Absent = a disc as wide as the rod (or 4 mm), as before, which blurs away every
    # ripple shorter than ~1.5 cm (all of the switch skin above ~4 kHz).
    d.strike(t, 1, st, pts, rc=k.get("rc", max(k["d"], 0.004)))


def horn_modes(hb, rt, Lt, rm, a, n=4, Qw=40.0, r_mic=0.5, N=600):
    """The air inside a goblet, as a horn closed by the skin and open at the bottom: bowl (radius a at the skin,
    narrowing over depth hb to the throat radius rt) and neck (rt widening to rm at the open end, Lt from the skin).
    Solves the horn equation (S p')' + k^2 S p = 0 with p' = 0 at the skin and p = 0 just outside the mouth (0.61 rm).
    Each mode: frequency, how much air takes part (Lam, with the mode's pressure at the skin set to 1), how fast it
    dies (sound leaving the mouth as a point source, plus wall losses Qw) and what a mic r_mic from the mouth hears
    per unit of its pressure. The lowest mode is the bass note's air (the Helmholtz resonance); no lumped spring."""
    from scipy.linalg import eigh
    Le = Lt + 0.61 * rm
    x = np.linspace(0.0, Le, N + 1)
    r = np.where(x < hb, rt + (a - rt) * 0.5 * (1 + np.cos(np.pi * np.clip(x / hb, 0, 1))) ** 1.0, rt + (rm - rt) * np.clip((x - hb) / max(Lt - hb, 1e-6), 0, 1) ** 1.5)
    r = np.where(x < 0.35 * hb, a, np.where(x < hb, rt + (a - rt) * 0.5 * (1 + np.cos(np.pi * (x - 0.35 * hb) / (0.65 * hb))), r))
    S = np.pi * r ** 2; h = x[1] - x[0]
    Sm = 0.5 * (S[1:] + S[:-1])                         # between grid points
    K = np.zeros((N, N)); M = np.zeros((N, N))          # unknowns p_0 .. p_{N-1}; p_N = 0
    for i in range(N):
        if i > 0:
            K[i, i] += Sm[i - 1] / h; K[i, i - 1] -= Sm[i - 1] / h
        K[i, i] += Sm[i] / h
        if i < N - 1:
            K[i, i + 1] -= Sm[i] / h
        M[i, i] = S[i] * h * (0.5 if i == 0 else 1.0)
    ev, V = eigh(K, M)
    out = dict(f=[], Lam=[], sig=[], out=[])
    iL = int(round(Lt / h))
    for j in range(n):
        k = np.sqrt(max(ev[j], 0.0)); psi = np.append(V[:, j], 0.0); psi = psi / psi[0]
        Lam = float(np.sum(psi[:-1] ** 2 * np.diag(M)))
        dpsi = (psi[iL + 1] - psi[iL - 1]) / (2 * h) if iL < N else -psi[iL - 1] / h
        w = C * k
        out["f"].append(w / (2 * np.pi)); out["Lam"].append(Lam)
        out["sig"].append(C * S[iL] ** 2 * dpsi ** 2 / (8 * np.pi * Lam) + w / (2 * Qw))
        out["out"].append(-S[iL] * dpsi / (4 * np.pi * r_mic))
    out["volume"] = float(np.sum(S[:iL]) * h); out["profile"] = (x, r)
    return {k_: (np.array(v) if k_ in ("f", "Lam", "sig", "out") else v) for k_, v in out.items()}


def darabuka(fs=48000, os=4):
    """Goblet drum: 22 cm head over a 4.5 litre bowl, the throat as the Helmholtz neck. The skin tension is set so the
    first rim mode sits at f11, the neck length so the doum sits at f0."""
    p = P["darabuka"]
    a = p["a"]
    k11 = 3.8317 / a
    T = (p["sigma"] + p.get("wet", 1) * RHO / k11) * (2 * np.pi * p["f11"] / k11) ** 2
    F01 = 2.4048 / (2 * np.pi * a) * np.sqrt(T / p["sigma"])
    mk = lambda tune: make_head(a, sigma=p["sigma"], f01_vac=F01, Eh=p["Eh"], jmax=min(90, 2.405 * 14000.0 / F01), t60_lo=p["t60_lo"],
                                t60_hi=p["t60_hi"], f_hi=p["f_hi"], seed=21, wet_sides=p.get("wet", 1), dexp=p.get("dexp", 1.0), rough=p.get("rough", 0.0),
                                radiate=bool(p.get("radiate", 0)), split=p.get("split", 0.006), tune=tune)
    tune = {tuple(int(x) for x in k.split(",")): v for k, v in p.get("tune", {}).items()}
    head = mk(tune)
    if p.get("ring"):
        # The notes an edge stroke rings on are the skin's rim modes (1, 2, 3 ... waves round the rim). On a real head
        # they sit a few per cent off a perfect circle's; "ring" lists them as measured on the real drum and each
        # pair is moved there. Everything else (how strongly each sounds, how long) still comes out of the model.
        for m, ft in enumerate(p["ring"], start=1):
            ks = np.where((head["m"] == m))[0]
            ks = ks[np.argsort(head["j"][ks])[:2]]
            tune[(m, 1)] = tune.get((m, 1), 1.0) * ft / head["f"][ks].mean()
        head = mk(tune)
    if p.get("ring_t60"):
        # optional "ring_t60", absent = as before: T60 (s) of the (m, 1) pair for m = 1, 2, ... as read
        # off the real drum (null = leave the model's own loss). Only used where no mechanism was found:
        # the real (1,1) cluster at 329-394 Hz loses 26 dB in 45 ms after a tek (T60 ~0.1 s) while (2,1) and (5,1)
        # ring 0.35-0.42 s, so it is no frequency-smooth skin loss; a rocking drum body (1.5 kg goblet, I ~0.03
        # kg m2) can take at most ~1 /s from it (an estimate). Never lowers a mode's loss.
        for m, t6 in enumerate(p["ring_t60"], start=1):
            if not t6:
                continue
            ks = np.where(head["m"] == m)[0]; ks = ks[np.argsort(head["j"][ks])[:2]]
            add = np.maximum(6.91 / t6 - head["damp"][ks], 0.0)
            head["damp"][ks] += add; head["damp_mat"][ks] += add
    if p.get("horn"):
        # the goblet's air as a horn with several notes of its own (see horn_modes) instead of one lumped spring and
        # plug: the skin's round modes pump each of them, each pushes back, and each is heard out of the open bottom
        hn = p["horn"]
        hm = horn_modes(hn["hb"], hn["rt"], hn["Lt"], hn["rm"], a, n=int(hn.get("n", 4)), Qw=hn.get("Qw", 40.0),
                        r_mic=hn.get("r_mic", p.get("near", 0.4) + hn["Lt"]))
        d = Drum([(head, -1.0)], volume=1e6, port=None, fs=fs, os=os)
        ks = np.where(head["m"] == 0)[0]; nm = len(hm["f"])
        d.cm = dict(m=np.zeros(nm, int), gam=np.zeros(nm), n=np.arange(nm), ori=np.zeros(nm, int), w=2 * np.pi * hm["f"], Lam=hm["Lam"],
                    sig=hm["sig"], out=hm["out"] * hn.get("mouth", 1.0))
        d.cc = (np.arange(nm + 1, dtype=np.int64) * len(ks), np.zeros(nm * len(ks), np.int64), np.tile(ks, nm).astype(np.int64),
                np.tile(head["avol"][ks].astype(float), nm))
        d.horn = hm
        d.mic(0, p["mic_deg"], 0.5, p.get("mic_R", 0.4))
        d.hoop(ME)
        if p.get("near", 0):
            d.mic_near(0, off=p.get("near_off", 0.07), height=p["near"], phi=p.get("near_phi", 0.5))
        return d
    d = Drum([(head, -1.0)], volume=p["V"], port=dict(S=np.pi * p["neck_r"] ** 2, L=0.2, Q=p["Q"]), fs=fs, os=os)
    if p.get("pipe"):
        # The air in the goblet has a note of its own besides the bass: half a wave standing in the neck (near 960 Hz
        # on the real drum: a short-lived line that a doum sets off and an edge stroke does not). The skin's round
        # modes pump it, it pushes back on them, and it loses its energy out of the open end. vol = how much air takes
        # part (m3), Q = how fast it dies.
        pp = p["pipe"]; ks = np.where(head["m"] == 0)[0]; w = 2 * np.pi * pp["f"]
        d.cm = dict(m=np.zeros(1, int), gam=np.zeros(1), n=np.ones(1, int), ori=np.zeros(1, int), w=np.array([w]), Lam=np.array([pp["vol"]]), sig=np.array([w / (2 * pp["Q"])]))
        d.cc = (np.array([0, len(ks)], np.int64), np.zeros(len(ks), np.int64), ks.astype(np.int64), head["avol"][ks].astype(float))
    def f(L):
        d.port["L"] = L
        return d.linear_modes(1500)[0] - p["f0"]
    try:
        d.port["L"] = brentq(f, 0.01, 3.0, xtol=1e-4)
    except ValueError:
        d.port["L"] = 0.2
    if p.get("radiate", 0):
        d.port_radiation()
    # the mic sits over the skin; the open end of the neck is the drum's length further away, so its air cancels less
    # of the skin's bass at the mic than it would from far off
    d.port["mic_R"] = p.get("mic_R", 0.4) + p.get("length", 0.0)
    d.mic(0, p["mic_deg"], 0.5, p.get("mic_R", 0.4))
    if p.get("close", 0):
        d.mic_close(0, off=p.get("close_off", 0.08), height=p["close"], phi=0.5)
    d.hoop(ME)
    if p.get("near", 0):
        d.mic_near(0, off=p.get("near_off", 0.07), height=p["near"], phi=p.get("near_phi", 0.5))
        d.port["mic_R"] = p["near"] + p.get("length", 0.42)        # the open end of the neck is the drum's length further off
    return d


def _hand(k, v, **kw):
    # A fingertip is soft pulp over bone: it gives easily for the first millimetre and then hardly at all. "F1" (the
    # force in N at 1 mm of squash) with a high "alpha" says that; a plain stiff spring (K with alpha 1.6) kicks the
    # skin to finger speed inside two samples, which gives the tek a digital click.
    K = k["F1"] / 1e-3 ** k["alpha"] if k.get("F1") else k["K"]
    return lumped(k["mass"], K, k["alpha"], k["lam"], v, rough=k.get("rough", P["darabuka"].get("rough_hand", 0.0)),
                  rough_hz=k.get("rough_hz", P["darabuka"].get("rough_hz", 7000.0)), **kw)


def _g(k, g):
    """gesture_dar (optional per-stroke keys, see gesture_dar.py): a copy of the stroke's hand settings with this hit's
    own hand on it (multipliers on mass, F1, lam, rc, hold, hold_s, gap_ms). g None or {} = the settings as they are."""
    if not g:
        return k
    kk = dict(k)
    for key in ("mass", "F1", "lam", "rc", "hold", "hold_s", "gap_ms"):
        if ("g_" + key) in g and key in kk:
            kk[key] = kk[key] * g["g_" + key]
    return kk


def _fingers(d, t, v, k, spots, hold=0.0, hold_s=0.0):
    """A hand does not land as one block: each finger is its own small mass, a fraction of a millisecond to a few ms
    after the one before, the outer ones later and lighter. Order and gaps differ a little from stroke to stroke."""
    nf = len(spots)
    o = getattr(d, "t_origin", 0.0)            # where the render's zero sits in the piece: seeds follow the piece's time
    rng = np.random.default_rng(int((t + o if o else t) * 48000) + 7)
    gap = k.get("gap_ms", 0.9) * 1e-3
    for i, sp in enumerate(spots):
        kk = dict(k); kk["mass"] = k["mass"] / nf * (1.0 - 0.12 * i) / (1.0 - 0.06 * (nf - 1))
        ti = t + gap * i * (0.6 + 0.8 * rng.random())
        d.strike(ti, 0, _hand(kk, v * (1.0 - 0.1 * i) * (0.92 + 0.16 * rng.random()), hold=hold / nf, hold_s=hold_s),
                 [[(float(np.clip(sp[0] + 0.02 * rng.normal(), 0.02, 0.97)), sp[1] + 0.05 * rng.normal())]], rc=k["rc"])


def _spot(r, th, g, rmax=0.99):
    """where this hit lands: the written spot moved by the gesture's dr (share of the radius) and dth (rad; the drum
    turning on the lap against the mic moves every spot by the same angle)"""
    if not g:
        return r, th
    return float(np.clip(r + g.get("g_dr", 0.0), 0.02, rmax)), th + g.get("g_dth", 0.0)


def doum(d, t, v, g=None):
    """flat fingers near the centre, bounce off"""
    k = _g(P["darabuka"]["doum"], g)
    s = k.get("r", 0.28) / 0.28          # the hand lands off centre, like a real one; r moves it in or out
    spots = [(min(0.28 * s, 0.9), 0.05), (min(0.3 * s, 0.9), 0.5), (min(0.1 * s, 0.9), 0.3), (min(0.45 * s, 0.95), 0.3)]
    if g:
        spots = [_spot(r_, th_, g, 0.95) for r_, th_ in spots]
    nf = int(k.get("fingers", 1))
    if nf <= 1:
        d.strike(t, 0, _hand(k, v), [spots], rc=k["rc"])
    else:
        _fingers(d, t, v, k, spots[:nf])


def tek(d, t, v, th=0.4, g=None):
    """ring fingertip on the edge"""
    k = _g(P["darabuka"]["tek"], g)
    r, th = _spot(k["r"], th, g)
    d.strike(t, 0, _hand(k, v), [[(r, th)]], rc=k["rc"])


def ka(d, t, v, th=2.6, g=None):
    tek(d, t, v * 0.92, th=th, g=g)


def ghost(d, t, v, th=0.4, r=0.9, g=None):
    """a light fingertip tap just inside where the tek lands, the filler between the main strokes. At r 0.8 it came out
    only 4 dB under a full tek once the tek sits at the very edge; at 0.9 it sits 8 to 12 dB under."""
    k = dict(_g(P["darabuka"]["tek"], g)); k["mass"] *= 0.7
    r, th = _spot(r, th, g)
    d.strike(t, 0, _hand(k, v), [[(r, th)]], rc=k["rc"])


def slap(d, t, v, g=None):
    """fingers land and stay: the head is choked under the hand"""
    k = _g(P["darabuka"]["slap"], g)
    r = k["r"] + (g.get("g_dr", 0.0) if g else 0.0)
    dth = g.get("g_dth", 0.0) if g else 0.0
    nf = int(k.get("fingers", 1))
    if nf <= 1:
        d.strike(t, 0, _hand(k, v, hold=k["hold"], hold_s=k["hold_s"]), [[(r - 0.12, 1.2 + dth), (r + 0.03, 1.35 + dth), (r - 0.02, 1.05 + dth), (r + 0.13, 1.2 + dth)]], rc=k["rc"])
        return
    hd = k.get("heel")
    spots = [(r - 0.02, 1.05 + dth), (r + 0.03, 1.35 + dth), (r - 0.12, 1.2 + dth), (r + 0.13, 1.2 + dth)][:nf]
    if hd:
        # optional "heel": in a real slap the fingers whip onto the skin and come straight off (the skin's rim
        # notes ring on 0.2-0.3 s after a real slap, as after a tek), while the heel of the palm comes down a moment
        # later near the rim and stays pressed for a while: that slow push is the slap's low thump, and the rim modes
        # barely feel it (they do not move at the rim). "finger_hold" N in total stays on the fingers.
        # gesture_dar: g_heel scales the heel's weight and press (how much arm is behind it), g_heel_s how long it stays
        fh = k.get("finger_hold", 0.0)
        _fingers(d, t, v, k, spots, hold=fh, hold_s=k["hold_s"] if fh else 0.0)
        hw = g.get("g_heel", 1.0) if g else 1.0; hs = g.get("g_heel_s", 1.0) if g else 1.0
        kh = dict(k); kh.update(mass=hd["mass"] * hw, F1=hd["F1"], alpha=hd.get("alpha", k["alpha"]), lam=hd.get("lam", 0.1), rough=0.0)
        d.strike(t + hd.get("dt_ms", 1.5) * 1e-3 * (g.get("g_heel_dt", 1.0) if g else 1.0), 0,
                 _hand(kh, v * hd.get("vfac", 0.5), hold=hd["hold"] * hw, hold_s=hd["hold_s"] * hs),
                 [[(min(hd.get("r", 0.95) + g.get("g_dr", 0.0), 0.97) if g else hd.get("r", 0.95), 1.2 + hd.get("th", 0.0) + dth)]], rc=hd.get("rc", 0.015))
        return
    _fingers(d, t, v, k, spots, hold=k["hold"], hold_s=k["hold_s"])


def reverb_plate(fs=48000):
    """EMT-style reverb plate: steel, 1 x 2 m, 0.5 mm, damped."""
    return Plate(1.0, 2.0, 0.0005, fmax=11000.0, t60_lo=2.6, t60_hi=0.7, fs=fs, os=1)
