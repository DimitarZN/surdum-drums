"""The chain a stroke goes through after the drum: the player's hands into the solver (play), the drum's shell and
skin top added (finish_stem), the two tapan mics, the room, the keyed parallel compression on the tapan (heavy), the
reverb plate, the tape stage and the limiter.
"""
import json, os
import numpy as np

FS = 48000
HERE = os.path.dirname(os.path.abspath(__file__))

def play(inst, events, dur, scale=1.0, t_origin=0.0):
    """play the events on a fresh drum for `dur` seconds. t_origin: where this render's zero sits in the piece, in
    seconds (the strokes' own random draws are seeded from their time in the piece)."""
    from . import kit
    d = kit.tapan(scale=scale) if inst == "tapan" else kit.darabuka()
    if t_origin:
        d.t_origin = t_origin
    r0 = kit.P["tapan"]["prachka"]["r0"]
    for e in events:
        if e["inst"] != inst:
            continue
        t, v, j, st = e["t"], e["v"], e.get("j", 0.0), e["st"]
        # gesture_tapan.draw keys, all optional, absent = as before: how fast on top of the written speed, where
        # the knob / the stick's tip lands, grip, which part of the knob, the stick's tilt and how much of it lands
        if e.get("v_mul") is not None:
            v = v * e["v_mul"]
        kb = {k_: e[k_] for k_ in ("lift_mul", "rc_mul") if e.get(k_) is not None}
        ks = {k_: e[k_] for k_ in ("reach",) if e.get(k_) is not None}
        if st == "kukuda":
            kit.kukuda(d, t, v, r=e.get("r", 0.07 + 0.06 * abs(j)), th=e.get("th", 1.5 * j), **kb)
        elif st == "kukuda_dead":
            kit.kukuda(d, t, v, r=e.get("r", 0.07 + 0.06 * abs(j)), th=e.get("th", 1.5 * j), press=12.0, press_s=0.12, **kb)
        elif st == "prachka":
            kit.prachka(d, t, v, r0=e.get("r0", r0 + 0.05 * j), th=e.get("th", 1.2 + 0.25 * j), tilt=e.get("tilt"), **ks)
        elif st == "prachka_tip":
            kit.prachka(d, t, v, r0=e.get("r0", r0 + 0.05 * j), th=e.get("th", 1.2 + 0.25 * j), tilt=0.07, **ks)
        elif st == "prachka_buzz":
            kit.prachka(d, t, v, r0=e.get("r0", r0 + 0.05 * j), th=e.get("th", 1.2 + 0.25 * j), press=2.5, press_s=0.11, tilt=e.get("tilt"), **ks)
        elif inst == "darabuka" and st in ("doum", "tek", "ka", "slap", "ghost"):
            # gesture_dar (optional keys g_*, absent = as before): this hit's own speed factor, landing spot and hand
            g = {k_: e[k_] for k_ in e if k_.startswith("g_")} or None
            if g and "g_v" in g:
                v = v * g["g_v"]
            if st == "doum":
                kit.doum(d, t, v, g=g)
            elif st == "tek":
                kit.tek(d, t, v, th=e.get("th", 0.4), g=g)
            elif st == "ka":
                kit.ka(d, t, v, th=e.get("th", 2.6), g=g)
            elif st == "slap":
                kit.slap(d, t, v, g=g)
            else:
                kit.ghost(d, t, v, th=e.get("th", 0.4), g=g)
    y = d.render(dur)
    hi = kit.P["tapan"].pop("hi", None)          # the bass skin's top (tapan.hi) is added in the mix from the saved contact force
    out = np.stack(kit.two_mics(d, y)) if inst == "tapan" else np.stack([y.sum(0)])
    if hi is not None:
        kit.P["tapan"]["hi"] = hi
    if inst == "tapan":
        # `mic_db` on the strokes, from gesture_tapan.draw, absent = as before: the drum swings and turns on
        # its strap, so each skin is a little nearer or further from its mic from stroke to stroke
        from . import gesture_tapan
        gc = gesture_tapan.mic_curve(events, out.shape[1])
        if gc is not None:
            out = out * gc
    play.d = d                     # callers that want the contact force (kit.skin_hi) read it here
    return out, d.stats, d.trace, d.hoop_force.astype(np.float32), [float(h["a"]) for h in d.heads]


def _skin_args():
    from . import kit
    h = kit.darabuka().heads[0]
    return dict(radius=h["a"], T=h["T"], sigma=h["sigma"])


def E(t, inst, st, v, **kw):
    return dict(t=t, inst=inst, st=st, v=v, j=kw.pop("j", 0.0), **kw)


def room_ir(src, mics, dims=(5.2, 4.1, 2.9), absorb=0.28, N=9, dur=0.5):
    """Reflections of a box room by mirror images (no direct sound): pressure at each mic for a source that makes
    1 Pa at 1 m. Walls take `absorb` of the energy at each bounce."""
    from scipy.signal import butter, sosfilt
    C = 343.0
    refl = np.sqrt(1 - absorb)
    ax = []
    for L, x in zip(dims, src):
        n = np.arange(-N, N + 1)
        ax.append((np.concatenate([2 * n * L + x, 2 * n * L - x]), np.concatenate([np.abs(2 * n), np.abs(2 * n - 1)])))
    X, Y, Z = np.meshgrid(ax[0][0], ax[1][0], ax[2][0], indexing="ij")
    R = (ax[0][1][:, None, None] + ax[1][1][None, :, None] + ax[2][1][None, None, :]).ravel()
    pos = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    keep = R > 0
    pos, R = pos[keep], R[keep]
    out = np.zeros((len(mics), int(dur * FS)))
    for i, m in enumerate(mics):
        dist = np.linalg.norm(pos - np.array(m), axis=1)
        tt = dist / C * FS
        amp = refl ** R / dist
        i0 = np.floor(tt).astype(int); fr = tt - i0
        ok = i0 < out.shape[1] - 1
        np.add.at(out[i], i0[ok], amp[ok] * (1 - fr[ok])); np.add.at(out[i], i0[ok] + 1, amp[ok] * fr[ok])
    return sosfilt(butter(1, 6500.0, "low", fs=FS, output="sos"), out)


def tape(x, ceil):
    """a tape / transformer stage: the top of every peak is rounded off smoothly instead of being held down by a
    limiter (done at 4x the rate so the rounding adds no aliasing). Returns the signal and how many dB it takes off the
    hardest peak."""
    from scipy.signal import resample_poly
    up = resample_poly(x, 4, 1, axis=1)
    y = resample_poly(ceil * np.tanh(up / ceil), 1, 4, axis=1)
    return y, float(20 * np.log10(np.abs(x).max() / np.abs(y).max()))


def hall_ir(src, mics, dims, absorb, dur=1.8, rough=0.12, seed=5):
    """room_ir for a room that rings on: every mirror image out to `dur` seconds of travel, and each image past the
    first bounce moved by up to `rough` metres. Real walls are not mirrors; a box of perfect ones repeats its
    reflections at regular intervals and rings with a flutter."""
    from scipy.signal import butter, sosfilt
    C = 343.0
    refl = np.sqrt(1 - absorb); rmax = C * dur
    out = np.zeros((len(mics), int(dur * FS) + 2)); rng = np.random.default_rng(seed)
    ax = []
    for L, x in zip(dims, src):
        N = int(rmax / (2 * L)) + 2; n = np.arange(-N, N + 1)
        ax.append((np.concatenate([2 * n * L + x, 2 * n * L - x]), np.concatenate([np.abs(2 * n), np.abs(2 * n - 1)])))
    Y, Z = np.meshgrid(ax[1][0], ax[2][0], indexing="ij")
    RYZ = (ax[1][1][:, None] + ax[2][1][None, :]).ravel(); Y = Y.ravel(); Z = Z.ravel()
    for xi, rx in zip(*ax[0]):
        R = RYZ + rx
        for i, m in enumerate(mics):
            d = np.sqrt((xi - m[0]) ** 2 + (Y - m[1]) ** 2 + (Z - m[2]) ** 2)
            ok = np.logical_and(R > 0, d < rmax - 1.0)
            dd = d[ok] + np.where(R[ok] > 1, rng.uniform(-rough, rough, int(ok.sum())), 0.0)
            tt = dd / C * FS; i0 = np.floor(tt).astype(int); fr = tt - i0; amp = refl ** R[ok] / dd
            out[i] += np.bincount(i0, amp * (1 - fr), out.shape[1])[:out.shape[1]] + np.bincount(i0 + 1, amp * fr, out.shape[1] + 1)[:out.shape[1]]
    return sosfilt(butter(1, 6500.0, "low", fs=FS, output="sos"), out)


# mic: cardioid mics pointed at the drum take in a third of the sound that arrives from all round (0.577 in pressure)
ROOM = dict(dims=(5.2, 4.1, 2.9), absorb=0.32, tapan=(2.0, 1.7, 0.9), darabuka=(3.0, 2.1, 0.7), dajre=(2.6, 2.4, 1.0), R=0.4, mic=0.577)
# A score's mix.room picks where the drums stand. "box" is the small damped room above: about 0.3 s of reverberation,
# its reflections followed for the first 0.15 s. "hall" is 9.2 x 7.3 x 4.1 m with harder walls, about 1.2 s: recordings
# of tapan players carry a tail that falls 40 to 55 dB a second at the same rate in every band from 250 Hz to 4 kHz,
# which is a room of that size; in the box the same stroke falls 120 to 280 dB a second there.
HALL = dict(dims=(9.2, 7.3, 4.1), absorb=0.13, tapan=(3.496, 2.993, 0.9), darabuka=(4.496, 3.393, 0.7), dajre=(4.096, 3.693, 1.0),
            R=0.4, mic=0.577, dur=1.8, rough=0.12)
ROOMS = dict(box=ROOM, hall=HALL)


def room(src, pos):
    """what the room (room.name, a key of ROOMS) sends back to a pair of mics 40 cm from the drum (the direct sound is
    the close mic itself). src: the drum as heard by its close mic at R. pos: the drum's name. Returns stereo."""
    from scipy.signal import fftconvolve
    rm = ROOMS[room.name]
    key = (room.name, pos)
    if key not in room.ir:
        x, y, z = rm[pos]
        mics = [(x + 0.35, y - 0.2, z + 0.1), (x + 0.35, y + 0.2, z + 0.1)]
        if "dur" in rm:
            room.ir[key] = hall_ir(rm[pos], mics, rm["dims"], rm["absorb"], rm["dur"], rm["rough"])
        else:
            room.ir[key] = room_ir(rm[pos], mics, dims=rm["dims"], absorb=rm["absorb"])
    ir = room.ir[key]
    return rm["mic"] * np.stack([fftconvolve(src * rm["R"], ir[c]) for c in range(2)])


room.ir = {}
room.name = "box"


def limit(x, thr, look=0.003, rel=0.03):
    """look-ahead peak limiter on a stereo pair; returns the signal and the largest gain reduction in dB"""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
    n = int(look * FS)
    env = maximum_filter1d(np.abs(x).max(0), 2 * n + 1)
    g = np.minimum(1.0, thr / np.maximum(env, 1e-9))
    a = np.exp(-1 / (rel * FS)); out = np.empty_like(g); cur = 1.0
    for i in range(len(g)):                      # instant down, slow back up
        cur = g[i] if g[i] < cur else 1 - (1 - cur) * a
        out[i] = cur
    out = uniform_filter1d(minimum_filter1d(out, 2 * n + 1), n)
    return x * out, float(-20 * np.log10(out.min()))


# The mix settings:
#   bass_mic / switch_mic: dB on the tapan's two mics; par: parallel compression on the tapan's low end, keyed open
#   after a beater's boom; tape_tapan / tape_other: how many dB the tape stage may round off the hardest peak;
#   lufs: what the master pushes towards; piece_tapan: the tapan over the others in the piece, dB
P_MIX = dict(def_under=4.0, bass_mic=3.0, switch_mic=5.0, par=dict(thr=-30.0, ratio=8.0, att=0.0005, rel=0.15, mix=-4.0, lp=140.0, key=(-15.0, -9.0), hold=0.5), tape_tapan=3.0, tape_other=2.0,
             lufs=-16.0, piece_tapan=3.5)


def heavy(x):
    """parallel compression (see P_MIX.par); the level is put back so the dry part is as loud as it was"""
    pp = P_MIX.get("par")
    if not pp:
        return x
    if pp.get("off"):               # no squeezed copy: only the 20 Hz high-pass that ends this stage
        from scipy.signal import butter, sosfiltfilt
        return sosfiltfilt(butter(2, 20.0, "high", fs=FS, output="sos"), x)
    from . import power
    from scipy.signal import butter, sosfiltfilt
    pk = np.abs(x).max()
    # `lp` Hz, absent = the whole drum goes in: only the low end goes through the squeezed copy. With the whole drum in
    # it every ring after a hit came up with the boom: 560-1120 Hz sat 7-15 dB over the bare drum (and over the real
    # ones) from 150 ms on, a ringing in the mids that the bare drum does not have, and the top end came up too.
    xin = sosfiltfilt(butter(2, pp["lp"], "low", fs=FS, output="sos"), x) if pp.get("lp") else x
    c, gr = power.comp(xin / pk, pp["thr"], pp["ratio"], pp["att"], pp["rel"], look=pp.get("look", 0.004))
    c *= 10 ** (-pp["thr"] * (1 - 1 / pp["ratio"]) / 20)           # make-up: a full-scale peak comes out at full scale
    if pp.get("key"):
        # the squeezed copy is open only for `hold` s after a low-end hit that reached key[0]..key[1] dB
        # under the section's loudest (closed below, fully open above). The make-up lifts whatever is quiet by 26 dB,
        # which is the point after a beater's boom, and wrong on a thin-stick stroke played on its own: with only the
        # low end in the copy those came out as low thumps (9.5 ms wide, where a real one measures 1.1 ms).
        from scipy.ndimage import maximum_filter1d, uniform_filter1d
        a = np.abs(xin).max(0) / pk; n = int(pp.get("hold", 0.8) * FS)
        held = maximum_filter1d(a, n, origin=n // 2 - 1)             # the largest value of the last `hold` seconds
        g = np.clip((20 * np.log10(held + 1e-9) - pp["key"][0]) / (pp["key"][1] - pp["key"][0]), 0.0, 1.0)
        g = uniform_filter1d(g, int(0.01 * FS))
        from scipy.signal import lfilter
        k = np.exp(-1.0 / (pp.get("close", 0.35) * FS))               # it closes slowly, so the boom's tail is let down, not cut
        rel = lfilter([1 - k], [1, -k], g)
        c *= np.maximum(g, rel)
    heavy.gr = gr
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(2, 20.0, "high", fs=FS, output="sos"), x + 10 ** (pp["mix"] / 20) * pk * c)


_PLATE = {}


def plate_ir():
    """the reverb plate's impulse response [2, n] (kit.reverb_plate().impulse(2.6), stored: it takes minutes to compute)"""
    if "ir" not in _PLATE:
        _PLATE["ir"] = np.load(os.path.join(HERE, "data", "plate_ir.npz"))["y"]
    return _PLATE["ir"]


def plate(st, under):
    """the reverb plate, `under` dB below the dry sound"""
    from scipy.signal import fftconvolve, butter, sosfiltfilt
    ir = plate_ir()
    hp = butter(2, 180, "high", fs=FS, output="sos")
    rms = lambda x: np.sqrt(np.mean(x ** 2))
    n_ = st.shape[1]
    wet = sosfiltfilt(hp, np.stack([np.pad(fftconvolve(st.sum(0), ir[c]), (0, 1)) for c in range(2)]))
    dryp = np.pad(st, ((0, 0), (0, ir.shape[1])))
    wet *= rms(dryp[:, :n_]) / rms(wet[:, :n_]) * 10 ** (-under / 20)
    return dryp + wet


def pan(x, p):
    a = (p + 1) * np.pi / 4
    return np.stack([np.cos(a) * x, np.sin(a) * x])


def tap(y):
    """the tapan's two mics to stereo: bass-side mic up bass_mic dB, thin-stick side up switch_mic dB, its polarity flipped"""
    g = P_MIX.get("pickup")
    if g is not None:               # the bass-side mic as it is plus g times the thin-stick side (see renderer.TAPAN_VOICES)
        return pan(y[0], -0.1) + pan(g * y[1], 0.3)
    bm = 10 ** (P_MIX.get("bass_mic", 0.0) / 20)
    sm = 10 ** (P_MIX.get("switch_mic", 0.0) / 20)
    return pan(bm * y[0], -0.1) + pan(-sm * y[1], 0.3)


def tmono(y):
    g = P_MIX.get("pickup")
    return y[0] - y[1] if g is None else y[0] + g * y[1]


def dar(y):
    return pan(y[0], -0.2)


def inroom(close, src, pos):
    """close mics plus what the room sends back"""
    r = room(src, pos)
    o = np.zeros((2, r.shape[1])); o[:, :close.shape[1]] = close
    return o + r, 10 * np.log10(np.sum(r ** 2) / np.sum(close ** 2))


def tilt_top(x, ratio, fc=1000.0):
    """x with everything above fc at `ratio` times its level (a third of an octave to cross over, no phase shift)"""
    from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
    n = next_fast_len(len(x) + FS // 2, real=True)
    f = rfftfreq(n, 1 / FS)
    z = np.clip((np.log2(np.maximum(f, 1e-3) / fc) + 1 / 6) * 3, 0, 1); w = 0.5 - 0.5 * np.cos(np.pi * z)
    return irfft(rfft(x, n) * (1 - w + ratio * w), n)[:len(x)]


def finish_stem(y, hf, radii, cf, pre=0, n_full=None):
    """one drum's stem: skins and air from the render (y, rounded to float32), plus the shell worked out from the
    hoop forces hf and (tapan.hi, darabuka.hi) the skin's top from the contact force cf. pre, n_full: the render
    starts `pre` samples into a piece whose contact force would be `n_full` samples long (see kit.skin_hi_from)."""
    hk = dict(pre=pre, n_full=n_full) if (pre or n_full is not None) else {}
    from . import kit
    z = dict(y=y, radii=np.asarray(radii)); y = z["y"].astype(np.float32).astype(np.float64)
    if y.shape[0] == 2:
        sh = [kit.shell_from(hf, "tapan", z["radii"], mic=i) for i in (0, 1)]
        top = kit.P["tapan"].get("shell", {}).get("top")
        if top is not None:
            # optional `shell.top`, absent = as before: the wall's level above 1 kHz, where `shell.gain` sets it below.
            # Wood loses its top faster than its body, so a wall that answers harder does not get brighter with it.
            sh = [tilt_top(v, top / kit.P["tapan"]["shell"].get("gain", 1.0)) for v in sh]
        z["shell_db"] = 10 * np.log10(np.sum((sh[0] + sh[1]) ** 2) / np.sum((y[0] - y[1]) ** 2))
        y[0] += sh[0]; y[1] -= sh[1]                           # the second mic is polarity-flipped in the mix
        if kit.P["tapan"].get("hi") and cf is not None:
            h0 = kit.tapan(scale=float(z["radii"][0]) / kit.P["tapan"]["a"]).heads[0]
            hi = kit.skin_hi_from(np.asarray(cf, np.float32), "tapan", radius=h0["a"], T=h0["T"], sigma=h0["sigma"], **hk)
            k = min(len(hi), y.shape[1]); y[0, :k] += hi[:k]
    else:
        sh = kit.shell_from(hf, "darabuka", z["radii"])
        if cf is not None:
            sh = sh + kit.skin_hi_from(np.asarray(cf, np.float32), "darabuka", **_skin_args(), **hk)
        z["shell_db"] = 10 * np.log10(np.sum(sh ** 2) / np.sum(y[0] ** 2)); y[0] += sh
    z["y"] = y
    return z


# the def (dajre) in the same room
POS = ROOM["dajre"]               # where the def stands in the small room (m)
PAN = 0.3


def dajre_params():
    """the def's settings (data/params_dajre.json, handed to dajre2.render as keyword arguments)"""
    return json.load(open(os.path.join(HERE, "data", "params_dajre.json")))


def close_and_room(y, pan=PAN):
    """the def at its close mic (mono, Pa at 40 cm), panned, plus what the room (room()) sends back to a pair of mics
    40 cm from it"""
    a = (pan + 1) * np.pi / 4
    close = np.stack([np.cos(a) * y, np.sin(a) * y])
    from . import dajre2
    r = room(dajre2.room_src(y), "dajre")  # the room's own feed when p["room"] (else y, as before)
    o = np.zeros((2, r.shape[1])); o[:, :close.shape[1]] = close
    return o + r
