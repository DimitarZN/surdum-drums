"""Score in, audio out. Each drum is played in one continuous run of the solver (so every stroke lands on a skin that is
still moving from the ones before), then goes through the chain (chain.py): shell and skin top, the
two tapan mics, the room, the keyed parallel compression on the tapan, the reverb plate, tape and limiter.

    from surdum_drums import renderer
    out = renderer.render(score)          # dict(mix=[2, n] float64 at 48 kHz, stems={inst: [2, n]}, info=...)
    renderer.write(out, "take.wav", stems_dir="stems/")
"""
import contextlib
import time

import numpy as np

from . import chain
from .score import validate

FS = chain.FS
# which take of the human variation each drum draws (tapan 1, tarabuka 2, massive 3, dajre 6)
VAR_K = dict(tapan=1, darabuka=2, massive=3, dajre=6)
DEFAULT_LEVELS = dict(tapan=chain.P_MIX["piece_tapan"], massive=chain.P_MIX["piece_tapan"], darabuka=0.0, dajre=0.0)
# Another setting of the same tapan, asked for by a score with "tapan_voice": "heavy"; the massive tapan follows it.
# Nothing about the skin changes, so the note stays where it is. The beater lands on half the contact radius (more
# attack between 70 and 500 Hz), the shell answers the blow seven times as strongly (the knock from 500 Hz to 4 kHz),
# and the parallel compression on the low end is 6 dB stronger, takes in everything under 260 Hz and holds 1.2 s
# after a beater stroke (more body, and a note that dies more slowly).
#
# "natural" is the heavy tapan's drum heard the way a tapan is recorded, set against measurements of recorded mallet
# strokes. The skins lose their upper partials as fast as hide does (a thud in the mids, gone in a few
# hundredths of a second, where the plain skins ring on like a sheet) and are stiffer under stretch, so the note of a
# hard hit starts sharp and sags. The mics stand edge-on to the skins, where a listener in front of the player is,
# and hear the partials with waves round the rim that a mic on the skin's axis cancels. The pickup is the bass-side
# mic with a quarter of the thin-stick side, and nothing squeezes the low end. The wall answers seven times as
# strongly below 1 kHz and two and a half times above it, and the knob's rough wood is heard at a tenth: a
# real mallet stroke has no more top than that. The roughness comes in twice, as the wash over the skin's modelled partials
# and as a flicker in the force on the skin. The flicker adds nothing under 4 kHz and jolts of a fifth of the force
# above it, which the wash covers on the other voices; left at full under a wash of a tenth they stand out as short
# snaps at 10 to 20 kHz on every mallet hit, so it goes down with the wash. The sticks' own sound takes the mics'
# angle too (kit.two_mics, `stick_dir`): edge-on to the skins the mics stand at right angles to the way a stick
# moves, where it sends no sound, and the tick of the knob landing is not heard. `level_db` puts the tapan back to the loudness
# the heavy voice has in a phrase, so a score's levels hold; the massive tapan takes the same trim and comes out about
# 6 dB lower against the tapan than under the heavy voice, which is the level the drum itself gives. It is made for
# mix.room "hall" (chain.ROOMS).
TAPAN_VOICES = dict(plain=None, heavy=dict(rc_mul=0.5, shell_gain=7.0, par=dict(mix=2.0, lp=260.0, hold=1.2)),
                    natural=dict(rc_mul=0.5, shell_gain=7.0, shell_top=2.5, hi_mul=0.1, rough_mul=0.1, mic_deg=90.0, stick_dir=True, pickup=-0.25,
                                 low=dict(dexp=1.0, t60_hi=0.12, rough=0.1, Eh_mul=4.0), high=dict(dexp=1.0, t60_hi=0.06),
                                 par=dict(off=True), level_db=16.7))
DAJRE_SEED = 7          # the def's build (which frame modes, how the zil rims are bent): fixed, like a drum you own


def events_for(score, inst):
    """the score's strokes for one drum, in the form the engine reads"""
    out = []
    for e in score["strokes"]:
        if e["inst"] != inst:
            continue
        if inst in ("tapan", "massive"):
            out.append(dict(t=e["t"], inst="tapan", st=e["stroke"], v=e["v"], j=e.get("j", 0.0)))
        elif inst == "darabuka":
            d = dict(t=e["t"], inst="darabuka", st=e["stroke"], v=e["v"], j=0.0)
            if "th" in e:
                d["th"] = e["th"]
            out.append(d)
        else:
            d = dict(t=e["t"], st=e["stroke"], v=e["v"])
            if e["stroke"] != "shake":
                d["j"] = e.get("j", 0.3)
            for k in ("r", "th", "pair", "n", "rate", "cresc", "dur", "f"):
                if k in e:
                    d[k] = e[k]
            out.append(d)
    return out


def humanize(ev, inst, seed, amount):
    """human.humanize with the seed and amount handed in (not read from the environment)"""
    if amount <= 0:
        return ev
    if inst in ("tapan", "massive"):
        from . import gesture_tapan as g
    elif inst == "darabuka":
        from . import gesture_dar as g
    else:
        from . import gesture_dajre as g
    return g.draw(ev, seed + VAR_K[inst], amount)


def _end(e):
    if e["st"] == "roll":
        return e["t"] + (e.get("n", 14) - 1) / e.get("rate", 16.6)
    if e["st"] == "shake":
        return e["t"] + e.get("dur", 0.6)
    return e["t"]


# A drum whose first stroke comes later than SHIFT_AFTER seconds is played from SHIFT_TO seconds before that stroke
# (the drum is at rest until its first stroke, so the time before it is silence) and placed at its time in the piece.
# The strokes' own random draws are seeded from their time in the piece, so the tapan, the massive tapan and the
# tarabuka come out as a run from the start would make them. The dajre's zils do not: they are still settling on their
# pins when the first stroke comes, how far depends on how long they have waited, and their bouncing after the stroke
# follows from where they were, so a late dajre plays another take of its zils.
SHIFT_AFTER, SHIFT_TO = 1.0, 0.25
# The def's solver holds whole-length arrays at 4 and 16 times the sample rate (about 115 MB per second of audio). A
# def part longer than DAJRE_WHOLE seconds is played in parts of at most about DAJRE_PART seconds of strokes, cut at
# the widest gaps between strokes. Each part starts on a def at rest, rings on for DAJRE_RING seconds after its last
# stroke, and the parts are added at their places.
DAJRE_WHOLE, DAJRE_PART, DAJRE_RING = 12.0, 9.0, 2.0
# measured solver cost, CPU seconds per second of audio (for the progress line)
CPU_PER_S = dict(tapan=23.0, massive=26.0, darabuka=4.0, dajre=15.0)


def dajre_parts(ev, part=DAJRE_PART):
    """where to cut a def part: a list of (first, last + 1) index pairs into the time-sorted strokes `ev`. A cut goes
    between two strokes, in the widest gap that keeps the part's strokes within `part` seconds (in its second half
    where there is one); a roll or a shake keeps the hand busy for its whole length, so no cut falls inside one."""
    n = len(ev)
    busy = np.maximum.accumulate([_end(e) for e in ev])
    gap = [0.0] + [ev[i]["t"] - busy[i - 1] for i in range(1, n)]
    cuts, a = [], 0
    while ev[-1]["t"] - ev[a]["t"] > part:
        free = [i for i in range(a + 1, n) if gap[i] > 0]
        win = [i for i in free if ev[i]["t"] - ev[a]["t"] <= part]
        late = [i for i in win if ev[i]["t"] - ev[a]["t"] >= part / 2] or win
        if late:
            b = max(late, key=lambda i: (gap[i], i))
        elif free:
            b = free[0]
        else:
            break
        cuts.append(b); a = b
    edges = [0] + cuts + [n]
    return list(zip(edges[:-1], edges[1:]))


def _zil_catches(ev, p):
    """how many times a finger catches a zil disc in these strokes (a jingle once, a jingle roll once per stroke)"""
    k = 0
    for e in ev:
        if e["st"] == "jingle":
            k += 1
        elif e["st"] == "roll" and p.get("roll_kind", "jingle") == "jingle":
            k += int(e.get("n", 14))
    return k


def _play_dajre(ev, dur, origin, parts):
    """the def's close-mic signal (mono, 48 kHz) and the feed for the room, in one run or in parts"""
    from . import dajre2
    prm = chain.dajre_params()
    t_org = origin / FS
    if not parts:
        y = dajre2.render(ev, dur, seed=DAJRE_SEED, t_origin=t_org, **prm) if origin else \
            dajre2.render(ev, dur, seed=DAJRE_SEED, **prm)
        return y, 1
    p = dict(dajre2.P); p.update(prm)
    ev = sorted(ev, key=lambda e: e["t"])
    n = int(dur * FS)
    y = np.zeros(n); room = np.zeros(n); has_room = False
    cuts = dajre_parts(ev)
    for k, (a, b) in enumerate(cuts):
        part = ev[a:b]
        i0 = 0 if a == 0 else max(0, int(np.floor((part[0]["t"] - 0.05) * FS)))
        last = k == len(cuts) - 1
        end = dur if last else min(dur, max(_end(e) for e in part) + DAJRE_RING)
        loc = [dict(e, t=e["t"] - i0 / FS) for e in part]
        yk = dajre2.render(loc, end - i0 / FS, seed=DAJRE_SEED, t_origin=(origin + i0) / FS,
                           jf_skip=_zil_catches(ev[:a], p), **prm)
        rk = dajre2.LAST.get("room")
        rk = rk if rk is not None and len(rk) == len(yk) else yk
        has_room = has_room or dajre2.LAST.get("room") is not None
        if not last:                    # the ring has died by now; a short fade keeps the cut from stepping
            f = np.ones(len(yk)); nf = min(int(0.1 * FS), len(yk)); f[-nf:] = np.cos(np.linspace(0, np.pi / 2, nf)) ** 2
            yk = yk * f; rk = rk * f
        m = min(len(yk), n - i0)
        y[i0:i0 + m] += yk[:m]; room[i0:i0 + m] += rk[:m]
    dajre2.LAST["room"] = room if has_room else None
    return y, len(cuts)


@contextlib.contextmanager
def _voiced(voice):
    """the tapan set up as TAPAN_VOICES[voice] for as long as the block runs, then as it was"""
    v = TAPAN_VOICES.get(voice or "plain")
    if not v:
        yield
        return
    import copy
    from . import kit
    p = kit.P["tapan"]
    was = copy.deepcopy(p), copy.deepcopy(chain.P_MIX)
    p["kukuda"]["rc"] = p["kukuda"]["rc"] * v["rc_mul"]
    p.setdefault("shell", {})["gain"] = v["shell_gain"]
    chain.P_MIX["par"].update(v["par"])
    if "shell_top" in v:
        p["shell"]["top"] = v["shell_top"]
    if "hi_mul" in v and p.get("hi"):
        p["hi"]["gain"] = p["hi"]["gain"] * v["hi_mul"]
    if "rough_mul" in v and p["kukuda"].get("rough"):
        p["kukuda"]["rough"] = p["kukuda"]["rough"] * v["rough_mul"]
    if "mic_deg" in v:
        p["mic_deg"] = v["mic_deg"]
    if v.get("stick_dir"):
        p["stick_dir"] = 1
    if "pickup" in v:
        chain.P_MIX["pickup"] = v["pickup"]
    for skin in ("low", "high"):
        for k, x in v.get(skin, {}).items():
            if k == "Eh_mul":
                p[skin]["Eh"] = p[skin]["Eh"] * x
            else:
                p[skin][k] = x
    try:
        yield
    finally:
        p.clear(); p.update(was[0]); chain.P_MIX.clear(); chain.P_MIX.update(was[1])


@contextlib.contextmanager
def _in_room(name):
    """the drums standing in chain.ROOMS[name] for as long as the block runs"""
    was = chain.room.name
    chain.room.name = name or "box"
    try:
        yield
    finally:
        chain.room.name = was


def play_drum(inst, ev, dur, origin=0, full_dur=None, _parts=None, voice=None, room=None):
    """one drum's stem: stereo [2, n] at its close mics plus the room, in pascals at 40 cm (tapan: after the parallel
    compression). Returns (stem, info).
    origin: where the events' zero sits in the piece, in samples (the events are already moved by it), full_dur: the
    length the drum would have from the piece's start. Both only matter for a drum played from shortly before its
    first stroke; the result is the same drum as one played from the piece's start, shorter by `origin` samples.
    _parts: the def only: True or False plays it in parts or in one run whatever its length (None: by its length).
    voice: the tapan and the massive tapan only: a key of TAPAN_VOICES (None: plain).
    room: a key of chain.ROOMS (None: the small one, "box")."""
    if room and room != chain.room.name:
        with _in_room(room):
            return play_drum(inst, ev, dur, origin, full_dur, _parts, voice, room)
    if voice and voice != "plain" and inst in ("tapan", "massive"):
        with _voiced(voice):
            s, info = play_drum(inst, ev, dur, origin, full_dur, _parts)
        return s * 10 ** (TAPAN_VOICES[voice].get("level_db", 0.0) / 20), info
    t0 = time.process_time()
    shifted = origin > 0
    if inst in ("tapan", "massive", "darabuka"):
        name = "darabuka" if inst == "darabuka" else "tapan"
        kw = dict(scale=2.0 if inst == "massive" else 1.0) if name == "tapan" else {}
        if shifted:
            kw["t_origin"] = origin / FS
        y, st, tr, hf, rad = chain.play(name, ev, dur, **kw)
        d = chain.play.d
        if shifted:
            # The solver hears a skin through its mic directivity by a filter applied over the whole run at once, so
            # the last millisecond of the run wraps round onto its first. In a run from the piece's start that lands at
            # the start of the piece; here it would land a quarter of a second before the first stroke, where the
            # drum is still silent. That stretch is set to its true value, silence.
            y = y.copy(); y[:, :int(0.1 * FS)] = 0.0
        cf = d.contact_force[0].astype(np.float32)
        fk = dict(pre=origin, n_full=-(-int(full_dur / d.dt) // d.os)) if shifted else {}
        z = chain.finish_stem(y, hf, rad, cf, **fk)
        if name == "tapan":
            s, _ = chain.inroom(chain.tap(z["y"]), chain.tmono(z["y"]), "tapan")
            if shifted:
                # the parallel compression's key looks back half a second, and its filters read past the start of
                # the signal by mirroring it; with only a quarter of a second of silence before the first stroke the
                # mirror would show it the stroke. A second more of silence in front gives it what a run from the
                # piece's start would see.
                pad = min(origin, FS)
                s = chain.heavy(np.pad(s, ((0, 0), (pad, 0))))[:, pad:]
            else:
                s = chain.heavy(s)
        else:
            s, _ = chain.inroom(chain.dar(z["y"]), z["y"][0], "darabuka")
        info = dict(strokes=len(ev), contacts=int(len(st)))
    else:
        parts = (dur > DAJRE_WHOLE) if _parts is None else bool(_parts)
        y, k = _play_dajre(ev, dur, origin, parts)
        s = chain.close_and_room(y)
        info = dict(strokes=len(ev))
        if parts:
            info["parts"] = k
    if shifted:
        s = np.pad(s, ((0, 0), (origin, 0)))
    info["cpu_s"] = time.process_time() - t0
    info["audio_s"] = dur                  # what the solver played
    info["played_from_s"] = origin / FS
    return s, info


def master(s, lufs=None, tape_cap=None, limiter_max=0.0):
    """the section finish: cut the dead air after the tail, fades, peak to -3 dB, pushed towards
    `lufs` through the tape stage (which may round at most `tape_cap` dB off the hardest peak), the limiter, then the
    whole file to -1 dB true peak. With `limiter_max` above 0 the tape's output is pushed on into the limiter in half
    dB steps until the loudness is reached or the limiter takes `limiter_max` dB off a peak."""
    import pyloudnorm as pyln
    from scipy.signal import resample_poly
    lufs = chain.P_MIX.get("lufs", -19.0) if lufs is None else lufs
    tape_cap = chain.P_MIX["tape_other"] if tape_cap is None else tape_cap
    env = np.abs(s).max(0)
    last = np.where(env > env.max() * 10 ** (-50 / 20))[0][-1]      # no dead air after the tail has gone
    s = s[:, :min(s.shape[1], last + int(0.6 * FS))]
    s = _fade(s, fo=0.5)
    s = s * 10 ** (-3 / 20) / np.abs(s).max()
    lu0 = pyln.Meter(FS).integrated_loudness(s.T)
    push = float(np.clip(lufs - lu0, 0.0, 9.0))          # bring quiet, spiky sections up, a limiter holds the peaks
    while True:
        s2, sat = chain.tape(s * 10 ** (push / 20), 10 ** (-1.5 / 20))
        if sat <= tape_cap or push <= -3.0:
            break
        push -= 0.25
    s = s2
    if limiter_max <= 0:
        s, gr = chain.limit(s, 10 ** (-3 / 20))
        s *= 10 ** (-1 / 20) / np.abs(resample_poly(s, 4, 1, axis=1)).max()
        return s, dict(push_db=push, tape_db=sat, limiter_db=gr)
    meter = pyln.Meter(FS)

    def limited(gl):
        y, gr = chain.limit(s * 10 ** (gl / 20), 10 ** (-1.3 / 20))
        return y * 10 ** (-1 / 20) / np.abs(resample_poly(y, 4, 1, axis=1)).max(), gr

    gl = 0.0
    y, gr = limited(gl)
    while meter.integrated_loudness(y.T) < lufs and gl < 8.0:
        y2, gr2 = limited(gl + 0.5)
        if gr2 > limiter_max:
            break
        gl += 0.5; y, gr = y2, gr2
    return y, dict(push_db=push, tape_db=sat, limiter_db=gr, limiter_push_db=gl)


def _own_tape(s, cap):
    """a drum's own tape stage, before it meets the other drums: pushed in half dB steps until the tape rounds
    `cap` dB off its hardest peak, then its peak put back where it was. The body of every stroke comes up by about
    what the peak lost, and on the tapan the rounding puts harmonics over the low note (153 and 255 Hz over 51), which
    is what carries the boom on speakers that cannot play the note itself. Returns the signal and the dB taken off the
    hardest peak."""
    pk = np.abs(s).max()
    if cap <= 0 or pk <= 0:
        return s, 0.0
    x = s / pk; pu = 0.0
    while pu < 12.0:
        if chain.tape(x * 10 ** ((pu + 0.5) / 20), 1.0)[1] > cap:
            break
        pu += 0.5
    y, sat = chain.tape(x * 10 ** (pu / 20), 1.0)
    return y / np.abs(y).max() * pk, sat


def _mixdown(stems, mx):
    """the drums' stems (after their levels) to the finished mix: the hand drums' own tape if asked for, the sum, the
    plate, the master. Returns (mix, info)."""
    info = {}
    stems = dict(stems)
    for key, drums in (("hand_tape_db", ("darabuka", "dajre")), ("tapan_tape_db", ("tapan", "massive"))):
        cap = float(mx.get(key, 0.0))
        if cap > 0:
            for i in drums:
                if i in stems:
                    stems[i], sat = _own_tape(stems[i], cap)
                    info.setdefault(key, {})[i] = sat
    n = max(s.shape[1] for s in stems.values())
    dry = np.zeros((2, n))
    for s in stems.values():
        dry[:, :s.shape[1]] += s
    wet = chain.plate(dry, mx.get("plate_db", 15.0))
    if mx.get("master", True):
        tapan = any(i in stems for i in ("tapan", "massive"))
        cap = mx.get("tape_db", chain.P_MIX["tape_tapan"] if tapan else chain.P_MIX["tape_other"])
        out, info["master"] = master(wet, mx.get("lufs"), cap, float(mx.get("limiter_db", 0.0)))
    else:
        out = _trim_peak(wet)
    return out, info


def _fade(x, fin=0.004, fo=0.3):
    x = x.copy(); a = int(fin * FS); b = int(fo * FS)
    x[:, :a] *= np.linspace(0, 1, a); x[:, -b:] *= np.linspace(1, 0, b) ** 2
    return x


def _trim_peak(s):
    """no master: cut the dead air, fade out, true peak to -1 dB"""
    from scipy.signal import resample_poly
    env = np.abs(s).max(0)
    last = np.where(env > env.max() * 10 ** (-50 / 20))[0][-1]
    s = _fade(s[:, :min(s.shape[1], last + int(0.6 * FS))], fo=0.5)
    return s * 10 ** (-1 / 20) / np.abs(resample_poly(s, 4, 1, axis=1)).max()


def _play_job(task):
    return play_drum(*task)


def render(score, progress=None, jobs=1, _shift=True, _parts=None):
    """Render a score. Returns dict(mix, stems, info). mix: stereo float64 [2, n] at 48 kHz, peaks at -1 dBTP.
    stems: {instrument: stereo [2, n]}, each drum after its mix.levels and before the plate and the master, all the
    length of the whole piece and all scaled by one common factor that puts the loudest stem's peak at -1 dBFS. The
    stems summed are the dry mix, so their balance is the balance in the mix.
    jobs: how many drums to play at once, each in its own process (0 = one per drum, up to the machine's cores).
    The drums do not hear each other until the mix, so the samples are the same whatever `jobs` is. With jobs other
    than 1, call render from under `if __name__ == "__main__":` in a script (the worker processes import it).
    progress: a function that takes one line of text: the expected cost first, then a line as each drum is done.
    Each drum is played from shortly before its own first stroke (see SHIFT_AFTER)."""
    sc = validate(score)
    amount = sc["variation"]; seed = sc["seed"]; mx = sc.get("mix", {})
    insts = [i for i in ("tapan", "massive", "darabuka", "dajre") if any(e["inst"] == i for e in sc["strokes"])]
    evs = {i: events_for(sc, i) for i in insts}
    tail = sc.get("tail", 3.5 if "massive" in insts else 1.5)
    last = max(_end(e) for i in insts for e in evs[i])
    total = sc.get("duration", last + tail)
    levels = dict(DEFAULT_LEVELS); levels.update({k: v for k, v in mx.get("levels", {}).items()})
    voice = sc.get("tapan_voice", "plain")
    room_name = mx.get("room", "box")
    stems, info = {}, dict(instruments={}, seed=seed, variation=amount, tapan_voice=voice, room=room_name)
    tasks = []
    for i in insts:
        ev = humanize(evs[i], i, seed, amount)
        ev = [e for e in ev if e["t"] < total]
        if not ev:
            continue
        dur = min(total, max(_end(e) for e in ev) + tail)
        first = min(e["t"] for e in ev)
        if _shift and first > SHIFT_AFTER:
            origin = int(np.floor((first - SHIFT_TO) * FS))
            o = origin / FS
            tasks.append((i, [dict(e, t=e["t"] - o) for e in ev], dur - o, origin, dur, _parts, voice, room_name))
        else:
            tasks.append((i, ev, dur, 0, None, _parts, voice, room_name))
    if progress:
        cost = [(t[0], len(t[1]), t[2], CPU_PER_S[t[0]] * t[2]) for t in tasks]
        progress("expected solver time, about: " + ", ".join(f"{i} {c:.0f} s of CPU ({a:.1f} s of audio, {n} strokes)"
                                                              for i, n, a, c in cost))
    if jobs == 0:
        import os
        jobs = min(len(tasks), os.cpu_count() or 1)

    def done(task, res):
        if progress:
            inf = res[1]
            progress(f"{task[0]} done: {task[2]:.1f} s of audio in {inf['cpu_s']:.0f} s of CPU")

    if jobs > 1 and len(tasks) > 1:
        import concurrent.futures
        import multiprocessing
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(jobs, len(tasks)),
                                                    mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = [ex.submit(_play_job, t) for t in tasks]
            where = {f: k for k, f in enumerate(futs)}
            for f in concurrent.futures.as_completed(futs):
                done(tasks[where[f]], f.result())
            played = [f.result() for f in futs]
    else:
        played = []
        for t in tasks:
            if progress:
                progress(f"playing {t[0]}: {len(t[1])} strokes, {t[2]:.1f} s of audio")
            played.append(play_drum(*t))
            done(t, played[-1])
    for t, (s, inf) in zip(tasks, played):
        stems[t[0]] = s * 10 ** (levels.get(t[0], 0.0) / 20)
        info["instruments"][t[0]] = inf
    n = max(s.shape[1] for s in stems.values())
    out, minfo = _mixdown(stems, mx)
    info.update(minfo)
    pk = max(np.abs(s).max() for s in stems.values())
    stems = {k: np.pad(v, ((0, 0), (0, n - v.shape[1]))) * 10 ** (-1 / 20) / pk for k, v in stems.items()}
    info["peak_pa_at_40cm"] = float(pk)
    return dict(mix=out, stems=stems, info=info, score=sc)


def mix_stems(stems_dir, gains=None, **mix):
    """Mix a folder of stems again without playing the drums again. The stems of a render are the drums after their
    levels and before the hand drums' tape, the plate and the master, on one common scale, and none of those stages
    depends on that scale, so with no gains and the same `mix` keys this gives back the mix of the render they came
    from. gains: {drum: dB} on top of the level each stem already has. mix: the score's `mix` keys other than
    `levels` (plate_db, lufs, master, hand_tape_db, tapan_tape_db, tape_db, limiter_db). Returns dict(mix, info)."""
    import os
    import soundfile as sf
    known = ("plate_db", "lufs", "master", "hand_tape_db", "tapan_tape_db", "tape_db", "limiter_db")
    for k in mix:
        if k not in known:
            raise ValueError(f"unknown mix key {k!r} (known: {', '.join(known)})")
    mix = {k: v for k, v in mix.items() if v is not None}
    order = [i for i in ("tapan", "massive", "darabuka", "dajre") if os.path.isfile(os.path.join(stems_dir, i + ".wav"))]
    if not order:
        raise ValueError(f"no stems in {stems_dir} (looked for tapan.wav, massive.wav, darabuka.wav, dajre.wav)")
    gains = dict(gains or {})
    for k in gains:
        if k not in order:
            raise ValueError(f"no stem for {k!r} in {stems_dir}; it holds {', '.join(order)}")
    stems = {}
    for i in order:
        y, fs = sf.read(os.path.join(stems_dir, i + ".wav"), always_2d=True)
        if fs != FS or y.shape[1] != 2:
            raise ValueError(f"{i}.wav is not a stem of a render (48 kHz stereo expected)")
        stems[i] = y.T * 10 ** (float(gains.get(i, 0.0)) / 20)
    out, info = _mixdown(stems, mix)
    info.update(stems=order, gains_db={i: float(gains.get(i, 0.0)) for i in order})
    return dict(mix=out, info=info)


def write(result, path, stems_dir=None, subtype="PCM_24"):
    """write the mix (and the stems, one wav per drum) as 48 kHz wav files"""
    import os
    import soundfile as sf
    sf.write(path, result["mix"].T, FS, subtype=subtype)
    paths = [path]
    if stems_dir:
        os.makedirs(stems_dir, exist_ok=True)
        for k, v in result.get("stems", {}).items():
            p = os.path.join(stems_dir, f"{k}.wav")
            sf.write(p, v.T, FS, subtype=subtype)
            paths.append(p)
    return paths
