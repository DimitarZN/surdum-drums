"""surdum-drums: the command line.

    surdum-drums render score.json -o take.wav [--stems stems/] [--mp3]     score -> wav (and one wav per drum)
    surdum-drums mix stems/ -o take2.wav [--gain DRUM=DB ...]               the stems of a render mixed again, in seconds
    surdum-drums check score.json                                          validate only: every problem, one per line
    surdum-drums strokes [instrument]                                      the vocabulary: strokes, speeds, sound
    surdum-drums describe take.wav | score.json [--json] [--stems DIR]     what was played, in numbers
"""
import argparse
import json
import sys
import time


def _vocab(inst=None):
    from .score import vocabulary, ALIASES_INST, ALIASES_STROKE, SPOT, SPOT_FOR
    v = vocabulary()
    lines = []
    for i, d in v.items():
        if inst and ALIASES_INST.get(inst, inst) != i:
            continue
        al = sorted(k for k, x in ALIASES_INST.items() if x == i)
        lines.append(f"{i}" + (f"  (also: {', '.join(al)})" if al else ""))
        for s, x in d.items():
            extra = SPOT_FOR.get(i, {}).get(s, tuple(SPOT[i]))
            if i == "darabuka" and s in ("doum", "slap"):
                extra = ()
            lines.append(f"  {s:13s} {x['v_min']:4.1f} to {x['v_max']:4.1f} m/s  hand: {x['hand']:8s} {x['sound']}")
            if extra:
                lines.append(f"  {'':13s} optional: {', '.join(extra)}")
        a = ALIASES_STROKE.get(i)
        if a:
            lines.append("  aliases: " + ", ".join(f"{k} = {x}" for k, x in a.items()))
        lines.append("")
    return "\n".join(lines)


def _out_path(out):
    """the output file: a name without an extension gets .wav, and its folder is made if it is missing. Returns
    (path, problem); problem is None when the path can be written."""
    import os
    root, ext = os.path.splitext(out)
    if not ext:
        out += ".wav"
    elif ext.lower() not in (".wav", ".flac", ".aif", ".aiff"):
        return out, f"the output must be a .wav, .flac or .aiff file, got {out}"
    folder = os.path.dirname(os.path.abspath(out))
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as e:
        return out, f"cannot make the folder {folder}: {e.strerror}"
    if os.path.isdir(out):
        return out, f"{out} is a folder"
    if not os.access(folder, os.W_OK) or (os.path.exists(out) and not os.access(out, os.W_OK)):
        return out, f"cannot write {out}"
    return out, None


class _Unreadable(Exception):
    """a file that cannot be read, with one line saying why"""


def _load_score(path):
    """the score in a file, or raise _Unreadable with one line saying why it cannot be read"""
    from .score import load
    ScoreError = _Unreadable
    try:
        return load(path)
    except FileNotFoundError:
        raise ScoreError(f"no such file: {path}")
    except IsADirectoryError:
        raise ScoreError(f"{path} is a folder, not a score")
    except UnicodeDecodeError:
        raise ScoreError(f"{path} is not a text file")
    except json.JSONDecodeError as e:
        raise ScoreError(f"{path} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}")
    except OSError as e:
        raise ScoreError(f"cannot read {path}: {e.strerror}")


def _mp3(wav):
    """an mp3 next to the wav, as a list of the paths written (none without ffmpeg)"""
    import os
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        print("no ffmpeg on this machine: mp3 skipped")
        return []
    mp = os.path.splitext(wav)[0] + ".mp3"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", wav, "-codec:a", "libmp3lame", "-b:a", "192k", mp], check=True)
    return [mp]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="surdum-drums", description="Physically modelled tapan, massive tapan, tarabuka and dajre. No samples.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a score to a wav file")
    r.add_argument("score", help="the score, a JSON file")
    r.add_argument("-o", "--out", default=None, help="output wav (default: next to the score); a missing folder is made")
    r.add_argument("--stems", default=None, help="folder for one wav per drum")
    r.add_argument("--mp3", action="store_true", help="also write an mp3 next to the wav (needs ffmpeg)")
    r.add_argument("--seed", type=int, default=None, help="override the score's seed")
    r.add_argument("--variation", type=float, default=None, help="override the score's variation (0 to 1.5; 1 is a real player)")
    r.add_argument("--jobs", type=int, default=1, help="drums played at once, one process each (0 = one per drum, up to the cores); same samples either way")
    r.add_argument("--quiet", action="store_true", help="no progress lines")
    m = sub.add_parser("mix", help="mix the stems of a render again with other levels, in seconds")
    m.add_argument("stems", help="the stems folder of a render")
    m.add_argument("-o", "--out", required=True, help="output wav")
    m.add_argument("--gain", action="append", default=[], metavar="DRUM=DB",
                   help="dB on top of the level the stem already has, as in --gain darabuka=8 (repeat for more drums)")
    m.add_argument("--plate-db", type=float, default=15.0, help="the reverb plate, dB under the dry sound (default 15)")
    m.add_argument("--lufs", type=float, default=None, help="loudness the master aims at (default -16)")
    m.add_argument("--no-master", action="store_true", help="no tape and limiter, only the peak set to -1 dBTP")
    m.add_argument("--hand-tape-db", type=float, default=None, help="each hand drum through its own tape first, rounding this many dB off its hardest peak (default 0)")
    m.add_argument("--tapan-tape-db", type=float, default=None, help="the tapan and the massive tapan each through a tape of their own first, rounding this many dB off the hardest peak (default 0)")
    m.add_argument("--tape-db", type=float, default=None, help="dB the master's tape may round off the hardest peak (default 3 with a tapan, 2 without)")
    m.add_argument("--limiter-db", type=float, default=None, help="dB the master's limiter may take off a peak on the way to --lufs (default 0)")
    m.add_argument("--mp3", action="store_true", help="also write an mp3 next to the wav (needs ffmpeg)")
    c = sub.add_parser("check", help="validate a score")
    c.add_argument("score", help="the score, a JSON file")
    s = sub.add_parser("strokes", help="list the stroke vocabulary")
    s.add_argument("instrument", nargs="?", help="tapan, massive, darabuka or dajre (default: all)")
    d = sub.add_parser("describe", help="measure a wav file or a score")
    d.add_argument("what", help="a wav file or a score")
    d.add_argument("--json", action="store_true", help="the numbers as JSON")
    d.add_argument("--stems", default=None, help="with a wav: the stems folder of the same render, for each drum's level in the mix")
    a = ap.parse_args(argv)
    if a.cmd == "render" and a.jobs < 0:
        print(f"--jobs must be 0 or more; got {a.jobs}")
        return 1

    if a.cmd == "strokes":
        from .score import ALIASES_INST, INSTRUMENTS
        if a.instrument and ALIASES_INST.get(a.instrument, a.instrument) not in INSTRUMENTS:
            print(f"unknown instrument {a.instrument!r}; the drums are {', '.join(INSTRUMENTS)} "
                  f"(also: {', '.join(sorted(ALIASES_INST))})")
            return 1
        print(_vocab(a.instrument))
        return 0
    from .score import validate, ScoreError
    if a.cmd == "check":
        try:
            sc = validate(_load_score(a.score))
        except (ScoreError, _Unreadable) as e:
            print(e)
            return 1
        n = len(sc["strokes"])
        print(f"ok: {n} stroke{'' if n == 1 else 's'}, seed {sc['seed']}, variation {sc['variation']}")
        return 0
    if a.cmd == "describe":
        from .describe import describe_file, describe_score, describe_stems, report, DescribeError, to_json
        try:
            if a.what.lower().endswith(".json"):
                dd = describe_score(_load_score(a.what))
            else:
                dd = describe_file(a.what)
                if a.stems:
                    dd["stems"] = describe_stems(a.stems)
        except (ScoreError, DescribeError, _Unreadable) as e:
            print(e)
            return 1
        print(to_json(dd) if a.json else report(dd))
        return 0
    import os
    if a.cmd == "mix":
        from .score import ALIASES_INST
        gains = {}
        for g in a.gain:
            k, _, v = g.partition("=")
            try:
                gains[ALIASES_INST.get(k.strip(), k.strip())] = float(v)
            except ValueError:
                print(f"--gain takes DRUM=DB, as in darabuka=8; got {g!r}")
                return 1
        out, problem = _out_path(a.out)
        if problem:
            print(problem)
            return 1
        from .renderer import mix_stems, write
        try:
            res = mix_stems(a.stems, gains, plate_db=a.plate_db, lufs=a.lufs, master=not a.no_master,
                            hand_tape_db=a.hand_tape_db, tapan_tape_db=a.tapan_tape_db, tape_db=a.tape_db, limiter_db=a.limiter_db)
        except (ValueError, OSError, RuntimeError) as e:
            print(e)
            return 1
        paths = write(res, out)
        if a.mp3:
            paths += _mp3(out)
        print(f"wrote {', '.join(paths)}")
        return 0
    # render
    try:
        sc = _load_score(a.score)
        if a.seed is not None:
            sc["seed"] = a.seed
        if a.variation is not None:
            sc["variation"] = a.variation
        validate(sc)
    except (ScoreError, _Unreadable) as e:
        print(e)
        return 1
    out, problem = _out_path(a.out or os.path.splitext(a.score)[0] + ".wav")
    if problem is None and a.stems:
        try:
            os.makedirs(a.stems, exist_ok=True)
        except OSError as e:
            problem = f"cannot make the stems folder {a.stems}: {e.strerror}"
    if problem:
        print(problem)
        return 1
    from .renderer import render, write
    t0 = time.time()
    res = render(sc, progress=None if a.quiet else (lambda m: print(m, flush=True)), jobs=a.jobs)
    paths = write(res, out, stems_dir=a.stems)
    if a.mp3:
        paths += _mp3(out)
    if not a.quiet:
        for k, v in res["info"]["instruments"].items():
            print(f"{k}: {v['strokes']} strokes, {v['audio_s']:.1f} s of audio in {v['cpu_s']:.1f} s of CPU "
                  f"({v['audio_s'] / max(v['cpu_s'], 1e-9):.2f} s of audio per CPU second)")
        print(f"wrote {', '.join(paths)} in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
