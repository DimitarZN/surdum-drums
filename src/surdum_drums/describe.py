"""What did I just play? Measurements in plain numbers, for a player who cannot hear.

    describe_audio(x)      x: [channels, n] or [n] float at 48 kHz (a render's mix, or a wav you read)
    describe_file(path)    the same for a wav file
    describe_score(score)  the same questions asked of the score, before rendering anything
    describe_stems(dir)    each drum's loudness in a folder of stems, and how far it sits under the loudest drum
    report(d)              any of these as plain text
    to_json(d)             the same as JSON (a number that is not finite, such as the loudness of silence, is null)

Every number is a measurement of the signal, not a judgement. Where real players were measured, the real values are
given next to the number (REAL) so a reader can compare like with like.
"""
import numpy as np

FS = 48000
BANDS = [31, 63, 125, 250, 500, 1000, 2000, 4000, 8000]
REAL = dict(
    jump="largest sample-to-sample step over the stroke's own peak: real hand strokes 0.18-0.22 (studio maximum 0.45), "
         "tapan beater 0.06, switch 0.25; above 0.5 is a click",
    ghost="tarabuka ghost strokes sit about 9 dB under the main strokes",
    dynamics="real players: 15 to 20 dB between the softest and the hardest stroke of a phrase",
    rolls="tapan switch rolls 8 to 11 strokes a second, tarabuka finger rolls about 16.6",
    alike="two real hits of one stroke are never sample-identical: the most alike pair in a phrase stays under about 0.99",
)


class DescribeError(ValueError):
    """a file that cannot be described, with one line saying why"""


def _mono(x):
    x = np.asarray(x, np.float64)
    return x if x.ndim == 1 else x.mean(0)


def _db(x):
    return float(20 * np.log10(max(float(x), 1e-12)))


def onsets(m, fs=FS, rise_db=6.0, floor_db=40.0, margin_db=2.0, min_gap=0.045):
    """stroke onsets, from two bands: under 300 Hz (peak level over the last 50 ms, longer than a period of the
    massive tapan's note) and over 300 Hz (peak over the last 5 ms). A stroke is where a band's level jumps by `rise_db`
    within 10 ms and ends up `margin_db` louder than anything in that band 10 to 50 ms before (so a ringing tail that
    fluctuates is not a stroke), no more than `floor_db` under the band's loudest moment. Onsets closer than `min_gap`
    count once (a flam, or two drums landing together, is one). Soft strokes under a loud ringing drum are often not
    found. Returns (times s, peak level dBFS in the 30 ms after each)."""
    from scipy.signal import butter, sosfilt
    from scipy.ndimage import maximum_filter1d
    hop = int(0.0025 * fs)
    pad = int(0.1 * fs)
    mp = np.concatenate([np.zeros(pad), m])
    if len(m) < 16 * hop:
        return np.zeros(0), np.zeros(0)
    cand = []
    for kind, win in (("low", 0.05), ("high", 0.005)):
        y = sosfilt(butter(2, 300.0, kind, fs=fs, output="sos"), mp)
        if kind == "low":
            y = sosfilt(butter(2, 40.0, "high", fs=fs, output="sos"), y)
        w = int(win * fs)
        env = maximum_filter1d(np.abs(y), w, origin=(w - 1) // 2)[::hop] + 1e-12     # peak of the last `win` s
        L = 20 * np.log10(env)
        top = L.max()
        back = int(round(max(win, 0.045) / 0.0025)) + 4
        for i in range(back + 4, len(L)):
            if L[i] < top - floor_db:
                continue
            if L[i] - L[i - 4:i].min() > rise_db and L[i] > L[i - back:i - 4].max() + margin_db:
                cand.append(i * hop / fs - pad / fs)
    cand.sort()
    ts, pk = [], []
    for t in cand:
        if ts and t - ts[-1] < min_gap:
            continue
        a = max(int(t * fs) - 2 * hop, 0)
        seg = m[a:a + int(0.03 * fs)]
        if len(seg) == 0:
            continue
        ts.append(max(t, 0.0)); pk.append(_db(np.abs(seg).max()))
    return np.array(ts), np.array(pk)


def _bands(x, fs=FS):
    n = max(1 << 16, len(x))
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) ** 2; f = np.fft.rfftfreq(n, 1 / fs)
    e = np.array([X[(f >= c / 2 ** .5) & (f < c * 2 ** .5)].sum() for c in BANDS])
    return {f"{c} Hz": round(float(v), 1) for c, v in zip(BANDS, 10 * np.log10(e / e.sum() + 1e-12))}


def describe_audio(x, fs=FS):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return _describe_audio(x, fs)


def _describe_audio(x, fs=FS):
    import pyloudnorm as pyln
    from scipy.signal import resample_poly
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[None]
    if x.shape[1] == 0:
        raise DescribeError("there is no audio to describe (0 samples)")
    if x.shape[0] not in (1, 2):
        raise DescribeError(f"describe reads mono and stereo audio; this has {x.shape[0]} channels")
    if fs != FS:
        x = resample_poly(x, FS, fs, axis=1); fs = FS
    m = _mono(x)
    n = x.shape[1]
    pk = float(np.abs(x).max()) or 1e-12
    d = dict(duration_s=round(n / fs, 3), channels=int(x.shape[0]))
    d["peak_dbfs"] = round(_db(pk), 2)
    d["true_peak_dbtp"] = round(_db(np.abs(resample_poly(x, 4, 1, axis=1)).max()), 2)
    try:
        lu = float(pyln.Meter(fs).integrated_loudness(x.T))
        d["loudness_lufs"] = round(lu, 1) if np.isfinite(lu) else None      # None: too short, or silent
    except Exception:
        d["loudness_lufs"] = None
    rms = float(np.sqrt(np.mean(x ** 2))) or 1e-12
    d["crest_db"] = round(_db(pk / rms), 1)
    d["dc_offset"] = float(np.abs(x.mean(1)).max())
    d["clipped_samples"] = int(np.sum(np.abs(x) >= 0.999))
    # loudness over time: RMS level per half second, dBFS
    w = int(0.5 * fs)
    lv = [round(_db(np.sqrt(np.mean(m[i:i + w] ** 2)) + 1e-12), 1) for i in range(0, n - w // 2, w)]
    d["level_per_half_second_db"] = lv
    # strokes
    ts, pkl = onsets(m, fs)
    d["strokes_found"] = int(len(ts))
    if len(ts):
        span = max(ts[-1] - ts[0], 1e-3)
        d["strokes_per_second"] = round(float((len(ts) - 1) / span), 2) if len(ts) >= 3 and span >= 0.5 else None
        per_s = np.bincount(ts.astype(int), minlength=int(np.ceil(n / fs)))
        d["strokes_in_each_second"] = per_s.tolist()
        d["busiest_second"] = int(per_s.max())
        d["stroke_times_s"] = [round(float(t), 3) for t in ts]
        d["stroke_peaks_dbfs"] = [round(float(p), 1) for p in pkl]
        d["softest_stroke_db"] = round(float(pkl.min()), 1)
        d["hardest_stroke_db"] = round(float(pkl.max()), 1)
        d["softest_to_hardest_db"] = round(float(pkl.max() - pkl.min()), 1)
        if len(pkl) >= 5:
            d["dynamic_range_p5_p95_db"] = round(float(np.percentile(pkl, 95) - np.percentile(pkl, 5)), 1)
        med = float(np.median(pkl))
        d["quiet_share"] = round(float(np.mean(pkl < med - 6.0)), 2)
        if len(ts) > 2:
            ioi = np.diff(ts)
            d["gap_between_strokes_ms"] = dict(min=round(1e3 * float(ioi.min()), 1), median=round(1e3 * float(np.median(ioi)), 1),
                                               max=round(1e3 * float(ioi.max()), 1))
    # clicks: largest sample-to-sample step over each stroke's own peak (the stroke's "jump").
    # Bright metal (zils) makes big steps by itself (a full-scale 12 kHz tone steps 1.4), so a stroke with more than
    # 20 % of its energy over 6 kHz is reported but not flagged
    from scipy.signal import butter, sosfilt
    hp = sosfilt(butter(4, 6000.0, "high", fs=fs, output="sos"), m)
    jumps, flagged, bright = [], [], 0
    for t in ts:
        a = int(t * fs); seg = m[max(a - 96, 0):a + int(0.05 * fs)]
        if len(seg) > 2 and np.abs(seg).max() > 0:
            j = float(np.abs(np.diff(seg)).max() / np.abs(seg).max())
            hs = float(np.sum(hp[max(a - 96, 0):a + int(0.05 * fs)] ** 2) / (np.sum(seg ** 2) or 1e-12))
            jumps.append(j)
            if hs > 0.2:
                bright += 1
            elif j > 0.5:
                flagged.append(round(float(t), 3))
    d["click_check"] = dict(file_jump=round(float(np.abs(np.diff(m)).max() / (np.abs(m).max() or 1e-12)), 3),
                            worst_stroke_jump=round(max(jumps), 3) if jumps else None,
                            median_stroke_jump=round(float(np.median(jumps)), 3) if jumps else None,
                            bright_strokes_not_judged=bright,
                            possible_clicks_at_s=flagged,
                            verdict="no clicks found" if not flagged else "possible click: look at the times listed")
    # repetition: (a) the two most alike hits, (b) how strongly the stroke pattern repeats in time
    d["repetition"] = _repetition(m, ts, fs)
    d["octave_bands_db"] = _bands(m, fs)
    return d


def _repetition(m, ts, fs):
    out = {}
    W = int(0.04 * fs)
    segs, keep = [], []
    for t in ts[:120]:
        a = int(t * fs) - int(0.002 * fs)
        if a < 0 or a + W + 96 > len(m):
            continue
        s = m[a:a + W + 96]
        segs.append(s); keep.append(t)
    best = (0.0, None, None)
    if len(segs) >= 2:
        for i in range(len(segs)):
            a = segs[i][48:48 + W]; a = a / (np.linalg.norm(a) or 1e-12)
            for j in range(i + 1, len(segs)):
                b = segs[j]
                # best alignment within +-1 ms
                for sh in range(0, 97, 4):
                    bb = b[sh:sh + W]
                    r = float(np.dot(a, bb) / (np.linalg.norm(bb) or 1e-12))
                    if r > best[0]:
                        best = (r, keep[i], keep[j])
        out["most_alike_two_hits"] = dict(correlation=round(best[0], 4), at_s=[round(float(best[1]), 3), round(float(best[2]), 3)])
        out["identical_hits"] = bool(best[0] > 0.9999)
    if len(ts) >= 4:
        hop = 0.01
        nb = int(len(m) / fs / hop) + 1
        o = np.zeros(nb)
        for t in ts:
            o[min(int(t / hop), nb - 1)] += 1
        from scipy.ndimage import gaussian_filter1d
        o = gaussian_filter1d(o, 1.5); o = o - o.mean()
        ac = np.correlate(o, o, "full")[nb - 1:]
        ac = ac / (ac[0] or 1e-12)
        lo, hi = int(0.4 / hop), min(int(8.0 / hop), nb - 1)
        if hi > lo + 2:
            k = lo + int(np.argmax(ac[lo:hi]))
            out["pattern_repeats_every_s"] = round(k * hop, 2)
            out["pattern_repeat_strength"] = round(float(ac[k]), 2)
    return out


def _read(path):
    import os
    import soundfile as sf
    if not os.path.exists(path):
        raise DescribeError(f"no such file: {path}")
    if os.path.isdir(path):
        raise DescribeError(f"{path} is a folder, not an audio file")
    try:
        x, fs = sf.read(path, always_2d=True)
    except Exception:
        raise DescribeError(f"{path} is not an audio file that can be read (wav, flac or ogg)")
    if x.shape[0] == 0:
        raise DescribeError(f"{path} holds no audio (0 samples)")
    return x, fs


def describe_file(path):
    x, fs = _read(path)
    d = describe_audio(x.T, fs)
    d["file"] = str(path)
    return d


def describe_stems(folder):
    """each drum's stem in `folder` (one wav per drum, as `render --stems` writes them): its integrated loudness and
    how many dB it sits under the loudest stem. The stems are the drums at their levels in the mix, before the plate
    and the master, so this is the balance between the drums."""
    import glob
    import os
    import pyloudnorm as pyln
    if not os.path.isdir(folder):
        raise DescribeError(f"no such folder: {folder}")
    files = sorted(glob.glob(os.path.join(folder, "*.wav")))
    if not files:
        raise DescribeError(f"no wav files in {folder}")
    lu = {}
    for f in files:
        x, fs = _read(f)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                try:
                    v = float(pyln.Meter(fs).integrated_loudness(x))
                except Exception:
                    v = float("nan")
        lu[os.path.splitext(os.path.basename(f))[0]] = v if np.isfinite(v) else None
    top = max((v for v in lu.values() if v is not None), default=None)
    return {k: dict(loudness_lufs=round(v, 1) if v is not None else None,
                    db_re_loudest=round(v - top, 1) if v is not None else None) for k, v in lu.items()}


def _finite(v):
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def to_json(d):
    """a describe result as JSON; numbers that are not finite become null"""
    import json
    return json.dumps(_finite(d), indent=1, allow_nan=False)


def describe_score(score):
    """the same questions asked of the score itself (no audio): how many strokes, how dense, how wide the dynamics"""
    from .score import validate, hand_clashes
    sc = validate(score, hands=False)
    ev = sc["strokes"]
    d = dict(strokes=len(ev), span_s=round(ev[-1]["t"] - ev[0]["t"], 3), seed=sc["seed"], variation=sc["variation"])
    per = {}
    for e in ev:
        per.setdefault(e["inst"], {}).setdefault(e["stroke"], 0)
        per[e["inst"]][e["stroke"]] += 1
    d["counts"] = per
    ts = np.array([e["t"] for e in ev])
    if len(ts) > 1:
        d["strokes_per_second"] = round(float((len(ts) - 1) / max(ts[-1] - ts[0], 1e-3)), 2)
        d["strokes_in_each_second"] = np.bincount(ts.astype(int)).tolist()
    sp = {}
    for inst in per:
        v = np.array([e["v"] for e in ev if e["inst"] == inst])
        if len(v) >= 2:
            sp[inst] = dict(min=round(float(v.min()), 2), max=round(float(v.max()), 2),
                            spread_db=round(float(20 * np.log10(np.percentile(v, 95) / np.percentile(v, 5))), 1))
        else:
            sp[inst] = dict(min=round(float(v.min()), 2), max=round(float(v.max()), 2), spread_db=0.0)
    d["speed_m_s"] = sp
    soft = sum(1 for e in ev if e["stroke"] in ("ghost", "prachka_tip"))
    d["ghost_and_tip_share"] = round(soft / len(ev), 2)
    sw = [e for e in ev if e["inst"] in ("tapan", "massive")]
    if sw:
        d["tapan_switch_share"] = round(sum(e["stroke"].startswith("prachka") for e in sw) / len(sw), 2)
    cl = hand_clashes(ev)
    d["hand_clashes"] = len(cl)
    if cl:
        d["first_clashes"] = cl[:5]
    return d


def _wrap(head, v, indent, width=110):
    """a long list over several lines, each continuation lined up under the first value"""
    items = [str(x) for x in v]
    lines, cur = [], head + "["
    pad = " " * len(head) + " "
    for k, it in enumerate(items):
        piece = it + ("," if k < len(items) - 1 else "]")
        if len(cur) + len(piece) + 1 > width and cur.strip() not in ("", head.strip() + "["):
            lines.append(cur.rstrip())
            cur = pad
        cur += piece + " "
    lines.append(cur.rstrip())
    return "\n".join(lines)


def report(d, indent=""):
    """plain text, one measure per line (long lists wrap onto the lines after)"""
    lines = []
    skip = {"stroke_times_s", "stroke_peaks_dbfs"}
    for k, v in d.items():
        if k in skip:
            continue
        if k == "stems" and isinstance(v, dict):
            lines.append(f"{indent}stems (loudness, and dB under the loudest drum):")
            for i, x in v.items():
                lu = "silent" if x["loudness_lufs"] is None else f"{x['loudness_lufs']} LUFS, {x['db_re_loudest']:+.1f} dB"
                lines.append(f"{indent}  {i}: {lu}")
        elif isinstance(v, dict):
            lines.append(f"{indent}{k.replace('_', ' ')}:")
            lines.append(report(v, indent + "  "))
        elif isinstance(v, list) and len(v) > 12:
            lines.append(_wrap(f"{indent}{k.replace('_', ' ')}: ", v, indent))
        else:
            lines.append(f"{indent}{k.replace('_', ' ')}: {v}")
    return "\n".join(lines)
