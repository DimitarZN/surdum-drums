"""The score: what an agent writes. Plain JSON (or the same thing as Python dicts and lists).

    {
      "seed": 13,                 # which take: the same seed gives the same samples
      "variation": 1.0,           # hit-to-hit human variation: 0 = every stroke exactly as written, 1 = a real player
      "duration": 6.0,            # optional; default = last stroke + tail
      "tail": 1.5,                # optional; seconds of ring after the last stroke (default 1.5, 3.5 with the massive tapan)
      "mix": {"plate_db": 15, "lufs": -16, "master": true, "levels": {"tapan": 3.5}},
      "strokes": [
        {"t": 0.05, "inst": "tapan", "stroke": "kukuda", "v": 7.5},
        {"t": 0.40, "inst": "darabuka", "stroke": "tek", "v": 5.0, "th": 0.4}
      ]
    }

Times are absolute, in seconds from the start (no tempo, no bars: use surdum_drums.compose to make a grid). `v` is how
fast the beater, stick or hand is moving when it lands, in metres per second.
"""
import copy
import json
import os

INSTRUMENTS = ("tapan", "massive", "darabuka", "dajre")
ALIASES_INST = {"tarabuka": "darabuka", "darbuka": "darabuka", "darabukka": "darabuka", "def": "dajre", "daf": "dajre",
                "doira": "dajre", "davul": "tapan", "massive_tapan": "massive"}

# stroke vocabulary: name -> (playable speed range m/s, hand, words). The ranges are the ones the project played and
# measured; outside them the model was not checked (for example the dajre tak jumps about 15 dB above 4.3 m/s).
_TAPAN = {
    "kukuda": ((1.5, 11.0), "beater", "the heavy beater on the bass skin, open: a deep note near 51 Hz with a soft knock on top"),
    "kukuda_dead": ((1.5, 9.0), "beater", "the beater left on the skin: a short, choked thump"),
    "prachka": ((1.0, 16.0), "switch", "the thin switch across the high skin: a dry crack with a short ring"),
    "prachka_tip": ((0.5, 5.0), "switch", "only the switch's tip: a light tap, for ghost notes, drags and soft streams"),
    "prachka_buzz": ((3.0, 12.0), "switch", "the switch pressed into the skin after it lands: a short buzz"),
}
VOCAB = {
    "tapan": _TAPAN,
    "massive": dict({k: (rng, hand, words + " (on a drum twice as big, 104 cm: lower and longer)") for k, (rng, hand, words) in _TAPAN.items()},
                    kukuda=(_TAPAN["kukuda"][0], "beater", "the heavy beater on the bass skin of a drum twice as big (104 cm), "
                            "open: a sub boom with its strongest line near 22 Hz, a partial near 51 Hz a few dB under "
                            "it, and a soft knock on top; it rings for seconds")),
    "darabuka": {
        "doum": ((1.0, 6.5), "low", "flat fingers near the centre: the bass note (about 126 Hz) with the air of the goblet"),
        "tek": ((1.0, 7.0), "fingers", "right ring finger on the edge: a bright ringing crack"),
        "ka": ((1.0, 7.0), "fingers", "the left hand's tek, a little softer, on the other side of the skin"),
        "slap": ((2.0, 6.5), "low", "fingers whip onto the skin and the heel of the palm stays: a cracked, choked stroke"),
        "ghost": ((0.5, 3.0), "fingers", "a light fingertip just inside the edge, 8 to 12 dB under a tek: the filler"),
    },
    "dajre": {
        "dum": ((1.0, 6.0), "low", "fingers flat toward the centre of the frame drum: its low note (about 297 Hz) and a wash of zils"),
        "tak": ((1.0, 4.2), "fingers", "a fingertip on the very edge: a short knock that throws the zils"),
        "slap": ((1.0, 4.5), "low", "fingers land and stay a moment: a muted crack"),
        "jingle": ((1.0, 5.0), "fingers", "a finger on the frame right by a zil pair: mostly brass"),
        "roll": ((1.0, 5.0), "fingers", "a finger roll over the zils, n strokes at `rate` per second, rising by `cresc`"),
        "shake": ((0.1, 0.8), "frame", "the frame shaken in the hand for `dur` seconds at `f` shakes a second: zils only"),
    },
}
ALIASES_STROKE = {
    "tapan": {"beater": "kukuda", "dead": "kukuda_dead", "beater_dead": "kukuda_dead", "switch": "prachka",
              "switch_tip": "prachka_tip", "tip": "prachka_tip", "switch_buzz": "prachka_buzz", "buzz": "prachka_buzz"},
    "darabuka": {"dum": "doum", "bass": "doum", "tak": "tek"},
    "dajre": {"doum": "dum", "tek": "tak", "jingles": "jingle", "zil": "jingle"},
}
ALIASES_STROKE["massive"] = ALIASES_STROKE["tapan"]

# optional keys per stroke, with their allowed ranges
SPOT = {
    "tapan": {"j": (-1.0, 1.0)},
    "massive": {"j": (-1.0, 1.0)},
    "darabuka": {"th": (-6.3, 6.3)},
    "dajre": {"r": (0.0, 0.97), "th": (-6.3, 6.3), "j": (0.0, 1.0), "pair": (0, 4), "n": (1, 40), "rate": (4.0, 20.0),
              "cresc": (0.0, 1.0), "dur": (0.1, 3.0), "f": (2.0, 14.0)},
}
SPOT_FOR = {  # which optional keys each stroke takes
    "dajre": {"dum": ("r", "th", "j"), "tak": ("r", "th", "j"), "slap": ("r", "th", "j"), "jingle": ("pair", "j"),
              "roll": ("n", "rate", "j", "cresc"), "shake": ("dur", "f")},
}

# the two-hands rule (player.one_hand_at_a_time): a hand cannot land again inside its own recovery time (seconds)
HAND_GAP = dict(beater=0.14, switch=0.05, low=0.1, fingers=0.045, frame=0.0)
MIX_KEYS = {"plate_db": (0.0, 60.0), "lufs": (-30.0, -8.0), "master": None, "levels": None, "room": None,
            "hand_tape_db": (0.0, 6.0), "tapan_tape_db": (0.0, 9.0), "tape_db": (0.0, 6.0), "limiter_db": (0.0, 6.0)}
TOP_KEYS = ("seed", "variation", "duration", "tail", "mix", "strokes", "title", "notes", "version", "tapan_voice")
TAPAN_VOICES = ("plain", "heavy", "natural")
ROOMS = ("box", "hall")
TEXT_KEYS = ("note", "comment")          # free text on a stroke, ignored by the renderer
T_MAX = 600.0                            # the longest piece, seconds (strokes, duration and tail)
INT_KEYS = ("pair", "n")


class ScoreError(ValueError):
    """raised with every problem found, one per line"""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("the score has %d problem%s:\n  " % (len(self.problems), "" if len(self.problems) == 1 else "s")
                         + "\n  ".join(self.problems))


def load(path_or_obj):
    """a score from a .json path, a JSON string, or a dict (anything else is handed back as it is, for validate to
    refuse)"""
    if not isinstance(path_or_obj, (str, os.PathLike)):
        return copy.deepcopy(path_or_obj)
    s = os.fspath(path_or_obj)
    if s.lstrip().startswith(("{", "[")):
        return json.loads(s)
    with open(s) as f:
        return json.load(f)


def stroke_hand(inst, stroke):
    return VOCAB[inst][stroke][1]


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def validate(score, hands=True):
    """Check a score and return a clean copy (canonical names, defaults filled in, strokes sorted by time).
    Raises ScoreError listing every problem. hands=False skips the two-hands rule."""
    s = load(score)
    bad = []
    if not isinstance(s, dict):
        raise ScoreError(["the score must be a JSON object with a 'strokes' list"])
    for k in s:
        if k not in TOP_KEYS:
            bad.append(f"unknown top-level key '{k}' (known: {', '.join(TOP_KEYS)})")
    seed = s.get("seed", 13)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        bad.append(f"seed must be a whole number >= 0, got {seed!r}")
    var = s.get("variation", 1.0)
    if not _num(var) or not 0.0 <= var <= 1.5:
        bad.append(f"variation must be a number from 0 (none) to 1 (a real player's spread), at most 1.5; got {var!r}")
    for k in ("duration", "tail"):
        if k in s and (not _num(s[k]) or s[k] <= 0 or s[k] > T_MAX):
            bad.append(f"{k} must be a number of seconds above 0 (at most {T_MAX:g}), got {s[k]!r}")
    if s.get("tapan_voice", "plain") not in TAPAN_VOICES:
        bad.append(f"tapan_voice must be one of {', '.join(TAPAN_VOICES)}; got {s['tapan_voice']!r}")
    mix = s.get("mix", {})
    if not isinstance(mix, dict):
        bad.append("mix must be an object")
        mix = {}
    for k, v in mix.items():
        if k not in MIX_KEYS:
            bad.append(f"unknown mix key '{k}' (known: {', '.join(MIX_KEYS)})")
        elif k == "master":
            if not isinstance(v, bool):
                bad.append(f"mix.{k} must be true or false")
        elif k == "room":
            if v not in ROOMS:
                bad.append(f"mix.room must be one of {', '.join(ROOMS)}; got {v!r}")
        elif k == "levels":
            if not isinstance(v, dict):
                bad.append("mix.levels must be an object like {\"tapan\": 3.5, \"dajre\": -2}")
            else:
                for i_, db in v.items():
                    if ALIASES_INST.get(i_, i_) not in INSTRUMENTS:
                        bad.append(f"mix.levels: unknown instrument '{i_}'")
                    elif not _num(db) or abs(db) > 40:
                        bad.append(f"mix.levels.{i_} must be a number of dB between -40 and 40")
        else:
            lo, hi = MIX_KEYS[k]
            if not _num(v) or not lo <= v <= hi:
                bad.append(f"mix.{k} must be a number from {lo:g} to {hi:g}, got {v!r}")
    strokes = s.get("strokes")
    if not isinstance(strokes, list) or not strokes:
        bad.append("'strokes' must be a non-empty list of strokes like {\"t\": 0.05, \"inst\": \"tapan\", \"stroke\": \"kukuda\", \"v\": 6}")
        raise ScoreError(bad)
    out = []
    for i, e in enumerate(strokes):
        where = f"stroke {i}"
        if not isinstance(e, dict):
            bad.append(f"{where}: must be an object")
            continue
        if _num(e.get("t")):
            where += f" (t={e['t']:g})"
        inst_in = e.get("inst")
        if not isinstance(inst_in, str):
            bad.append(f"{where}: 'inst' must be the name of a drum as text ({', '.join(INSTRUMENTS)}), got {inst_in!r}")
            continue
        inst = ALIASES_INST.get(inst_in, inst_in)
        if inst not in INSTRUMENTS:
            bad.append(f"{where}: unknown instrument {inst_in!r}; play one of {', '.join(INSTRUMENTS)}")
            continue
        st_in = e.get("stroke", e.get("st"))
        if not isinstance(st_in, str):
            bad.append(f"{where}: 'stroke' must be the name of a stroke as text ({', '.join(VOCAB[inst])}), got {st_in!r}")
            continue
        st = ALIASES_STROKE.get(inst, {}).get(st_in, st_in)
        if st not in VOCAB[inst]:
            bad.append(f"{where}: {inst} has no stroke {st_in!r}; its strokes are {', '.join(VOCAB[inst])}")
            continue
        t = e.get("t")
        if not _num(t) or t < 0 or t > T_MAX:
            bad.append(f"{where}: 't' must be a time in seconds from 0 to {T_MAX:g}, got {t!r}")
            continue
        (lo, hi), hand, _ = VOCAB[inst][st]
        v = e.get("v", e.get("speed"))
        if not _num(v):
            bad.append(f"{where}: {inst} {st} needs 'v', the speed in m/s ({lo:g} to {hi:g})")
            continue
        if not lo <= v <= hi:
            bad.append(f"{where}: {inst} {st} at {v:g} m/s is outside its playable range {lo:g} to {hi:g} m/s")
            continue
        allowed = SPOT_FOR.get(inst, {}).get(st, tuple(SPOT[inst]))
        if inst == "darabuka" and st in ("doum", "slap"):
            allowed = ()
        c = dict(t=float(t), inst=inst, stroke=st, v=float(v))
        for k, x in e.items():
            if k in ("t", "inst", "stroke", "st", "v", "speed") + TEXT_KEYS:
                continue
            if k not in allowed:
                bad.append(f"{where}: {inst} {st} does not take '{k}'" + (f" (it takes: {', '.join(allowed)})" if allowed else ""))
                continue
            lo_, hi_ = SPOT[inst][k]
            if not _num(x) or not lo_ <= x <= hi_:
                bad.append(f"{where}: '{k}' must be from {lo_:g} to {hi_:g}, got {x!r}")
                continue
            if k in INT_KEYS and x != int(x):
                bad.append(f"{where}: '{k}' must be a whole number from {lo_:g} to {hi_:g}, got {x!r}")
                continue
            c[k] = int(x) if k in INT_KEYS else float(x)
        out.append(c)
    out.sort(key=lambda e: (e["t"], e["inst"]))
    if out and "duration" in s and _num(s["duration"]) and s["duration"] <= out[0]["t"]:
        bad.append(f"duration {s['duration']:g} s ends before the first stroke at {out[0]['t']:g} s")
    if hands:
        bad += hand_clashes(out)          # between the strokes that are otherwise fine, in the same pass
    if bad:
        raise ScoreError(bad)
    mix = dict(mix)
    if "levels" in mix:
        mix["levels"] = {ALIASES_INST.get(k, k): float(v) for k, v in mix["levels"].items()}
    clean = dict(seed=int(seed), variation=float(var), mix=mix, strokes=out)
    for k in ("duration", "tail", "title", "notes", "tapan_voice"):
        if k in s:
            clean[k] = s[k]
    return clean


def _busy(e):
    """how long a stroke keeps its hand busy (a roll keeps the fingers for all its strokes)"""
    if e["inst"] == "dajre" and e["stroke"] == "roll":
        return (e.get("n", 14) - 1) / e.get("rate", 16.6)
    return 0.0


def hand_clashes(strokes):
    """the two-hands rule: messages for strokes one hand cannot play (per instrument, each instrument its own player).
    On the tarabuka a finger stroke that lands less than 30 ms after the bass hand (and not at the same instant) is
    taken by the bass hand; strokes of the two hands at the same instant are fine, in either order."""
    msgs = []
    for inst in INSTRUMENTS:
        ev = [e for e in strokes if e["inst"] == inst]
        last = {}
        last_low = None
        for e in ev:
            h = stroke_hand(inst, e["stroke"])
            gap = HAND_GAP[h]
            if h in last and gap > 0:
                p = last[h]
                free = p["t"] + _busy(p) + gap
                if e["t"] < free - 1e-9:
                    msgs.append(f"{inst}: the {h} hand cannot play {e['stroke']} at {e['t']:.3f} s, it is still busy with "
                                f"{p['stroke']} at {p['t']:.3f} s (needs {gap * 1000:.0f} ms between its strokes; "
                                f"compose.two_hands(strokes) keeps the harder of two)")
            if h == "fingers" and last_low is not None and inst in ("darabuka",) and 1e-9 < e["t"] - last_low["t"] < 0.03:
                msgs.append(f"{inst}: {e['stroke']} at {e['t']:.3f} s lands {1000 * (e['t'] - last_low['t']):.0f} ms after "
                            f"{last_low['stroke']}: the bass hand coming down takes the finger stroke with it (keep 30 ms)")
            last[h] = e
            if h == "low":
                last_low = e
    return msgs


def vocabulary():
    """{instrument: {stroke: dict(v_min, v_max, hand, sound)}}"""
    return {i: {s: dict(v_min=r[0], v_max=r[1], hand=h, sound=w) for s, (r, h, w) in d.items()} for i, d in VOCAB.items()}
