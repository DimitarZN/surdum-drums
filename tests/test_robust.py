"""The validator's edge cases, the command line's error messages, describe on odd files, where a long def part is cut,
and a drum played from shortly before its first stroke giving the same samples as one played from the start."""
import json

import numpy as np
import pytest

import surdum_drums as sd
from surdum_drums import cli, compose, renderer as R


def one(t, inst, stroke, v, **kw):
    return dict(t=t, inst=inst, stroke=stroke, v=v, **kw)


def problems(score):
    with pytest.raises(sd.ScoreError) as e:
        sd.validate(score)
    return e.value.problems


def test_validator_types_and_bounds():
    assert "as text" in problems(dict(strokes=[one(0.1, ["tapan"], "kukuda", 6)]))[0]
    assert "as text" in problems(dict(strokes=[one(0.1, "darabuka", ["tek"], 4)]))[0]
    assert "from 0 to 600" in problems(dict(strokes=[one(700, "tapan", "kukuda", 6)]))[0]
    assert "ends before the first stroke" in problems(dict(duration=0.01, strokes=[one(0.05, "tapan", "kukuda", 6)]))[0]
    assert "whole number" in problems(dict(strokes=[one(0.1, "dajre", "jingle", 3, pair=2.7)]))[0]
    assert "whole number" in problems(dict(strokes=[one(0.1, "dajre", "roll", 3, n=1.5)]))[0]
    assert sd.validate(dict(strokes=[one(0.1, "dajre", "jingle", 3, pair=2.0)]))["strokes"][0]["pair"] == 2
    for bad in ([1, 2], None, "[1, 2]"):
        assert "JSON object" in problems(bad)[0]


def test_doum_and_finger_stroke():
    doum, ka = one(0.1, "darabuka", "doum", 4), one(0.1, "darabuka", "ka", 3, th=2.6)
    for s in ([doum, ka], [ka, doum]):                       # together is fine, in either order
        sd.validate(dict(strokes=s))
        assert len(compose.two_hands(s)) == 2
    late = dict(ka, t=0.11)                                  # 10 ms after the bass hand: taken by it
    assert "takes the finger stroke" in problems(dict(strokes=[doum, late]))[0]
    assert len(compose.two_hands([doum, late])) == 1
    sd.validate(dict(strokes=compose.two_hands([doum, late])))


def test_clashes_and_stroke_errors_in_one_pass():
    p = problems(dict(strokes=[one(0.1, "tapan", "kukuda", 6), one(0.15, "tapan", "kukuda", 6),
                               one(0.3, "darabuka", "tek", 40)]))
    assert len(p) == 2 and any("hand cannot play" in x for x in p) and any("playable range" in x for x in p)


def test_cli_clean_errors(tmp_path, capsys):
    assert cli.main(["check", str(tmp_path / "nope.json")]) == 1
    bad = tmp_path / "bad.json"; bad.write_text("{not json")
    assert cli.main(["check", str(bad)]) == 1
    assert cli.main(["render", str(bad)]) == 1
    arr = tmp_path / "arr.json"; arr.write_text("[1, 2]")
    assert cli.main(["check", str(arr)]) == 1
    assert cli.main(["describe", str(tmp_path / "nope.wav")]) == 1
    notwav = tmp_path / "x.wav"; notwav.write_text("hello")
    assert cli.main(["describe", str(notwav)]) == 1
    assert cli.main(["strokes", "cajon"]) == 1
    out = capsys.readouterr().out
    assert "Traceback" not in out and "no such file" in out and "not valid JSON" in out


def test_describe_silence_is_valid_json(tmp_path, capsys):
    import soundfile as sf
    sf.write(str(tmp_path / "s.wav"), np.zeros((48000, 2)), 48000)
    assert cli.main(["describe", str(tmp_path / "s.wav"), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["loudness_lufs"] is None


def test_report_prints_every_level():
    lv = [round(-10.0 - 0.1 * i, 1) for i in range(40)]
    text = sd.report(dict(level_per_half_second_db=lv))
    assert all(str(x) in text for x in lv) and "..." not in text


def test_dajre_parts():
    ev = [dict(t=0.1 + 0.25 * i, st="tak") for i in range(40)]           # 10 s of taks
    ev += [dict(t=10.6, st="roll", n=40, rate=16.6)]                     # a roll of 2.3 s
    ev += [dict(t=13.0 + 0.3 * i, st="dum") for i in range(30)]
    cuts = R.dajre_parts(ev)
    assert cuts[0][0] == 0 and cuts[-1][1] == len(ev)
    for a, b in cuts:
        assert ev[b - 1]["t"] - ev[a]["t"] <= R.DAJRE_PART
        if a:
            assert ev[a]["t"] > max(R._end(e) for e in ev[:a])         # never inside a roll


def test_late_drum_same_samples():
    """a drum whose first stroke is late is played from shortly before it; the samples match a render from 0"""
    sc = dict(seed=3, variation=1.0, tail=0.3, mix=dict(master=False),
              strokes=[one(1.6, "darabuka", "doum", 4.0), one(1.8, "darabuka", "tek", 4.0, th=0.4)])
    a = sd.render(sc, _shift=False)
    b = sd.render(sc)
    assert b["info"]["instruments"]["darabuka"]["played_from_s"] > 1.0
    x, y = a["stems"]["darabuka"], b["stems"]["darabuka"]
    assert x.shape == y.shape
    assert np.abs(x - y).max() < 1e-9 * np.abs(x).max()


def test_mix_stems_gives_back_the_mix(tmp_path, capsys):
    """the stems of a render mixed again with no gains are the render's own mix; a gain moves the balance"""
    sc = dict(seed=3, variation=1.0, tail=0.3,
              strokes=[one(0.05, "darabuka", "doum", 4.0), one(0.3, "darabuka", "tek", 4.0, th=0.4),
                       one(0.05, "dajre", "dum", 3.0), one(0.3, "dajre", "tak", 3.0)])
    out = sd.render(sc)
    sd.write(out, str(tmp_path / "take.wav"), stems_dir=str(tmp_path / "stems"))
    again = sd.mix_stems(str(tmp_path / "stems"))["mix"]
    assert again.shape == out["mix"].shape
    assert np.abs(again - out["mix"]).max() < 1e-4 * np.abs(out["mix"]).max()       # the stems are 24-bit files
    louder = sd.mix_stems(str(tmp_path / "stems"), {"dajre": 12.0})["mix"]
    n = min(louder.shape[1], again.shape[1])            # the master cuts the dead air, so the lengths can differ
    assert np.abs(louder[:, :n] - again[:, :n]).max() > 1e-2
    assert cli.main(["mix", str(tmp_path / "stems"), "-o", str(tmp_path / "t2.wav"), "--gain", "cajon=3"]) == 1
    assert "no stem for" in capsys.readouterr().out
    assert cli.main(["mix", str(tmp_path / "stems"), "-o", str(tmp_path / "t2.wav"), "--gain", "dajre=6"]) == 0
    assert (tmp_path / "t2.wav").exists()


def test_tapan_voice_heavy():
    """the heavy voice is another setting of the same drum: more body, the same note, and the plain drum is back
    as it was afterwards"""
    from surdum_drums import kit, chain
    from surdum_drums.score import validate, ScoreError
    sc = dict(seed=3, variation=0.0, tail=0.5, mix=dict(master=False, plate_db=60.0), strokes=[one(0.05, "tapan", "kukuda", 8.0)])
    with pytest.raises(ScoreError):
        validate(dict(sc, tapan_voice="loud"))
    was = kit.P["tapan"]["kukuda"]["rc"], dict(kit.P["tapan"]["shell"]), dict(chain.P_MIX["par"])
    plain = sd.render(sc)
    heavy = sd.render(dict(sc, tapan_voice="heavy"))
    assert (kit.P["tapan"]["kukuda"]["rc"], kit.P["tapan"]["shell"], chain.P_MIX["par"]) == was
    assert heavy["info"]["tapan_voice"] == "heavy" and plain["info"]["tapan_voice"] == "plain"

    def low(r):
        x = r["stems"]["tapan"].mean(0) * r["info"]["peak_pa_at_40cm"]
        S = np.abs(np.fft.rfft(x, 1 << 17)); fr = np.fft.rfftfreq(1 << 17, 1 / sd.FS)
        b = np.logical_and(fr > 30, fr < 80)
        return fr[b][np.argmax(S[b])], np.sum(S[np.logical_and(fr >= 70, fr < 250)] ** 2)

    (f0, e0), (f1, e1) = low(plain), low(heavy)
    assert abs(f1 - f0) < 1.5
    assert e1 > 1.5 * e0


def test_tapan_voice_natural_in_the_hall():
    """the natural voice and the hall: the same note, a tail that the small room does not have, and the drum and the
    room back as they were afterwards"""
    import copy
    from surdum_drums import kit, chain
    from surdum_drums.score import validate, ScoreError
    sc = dict(seed=3, variation=0.0, tail=1.0, mix=dict(master=False, plate_db=60.0), strokes=[one(0.05, "tapan", "kukuda", 8.0)])
    with pytest.raises(ScoreError):
        validate(dict(sc, mix=dict(sc["mix"], room="cave")))
    was = copy.deepcopy(kit.P["tapan"]), copy.deepcopy(chain.P_MIX), chain.room.name
    heavy = sd.render(dict(sc, tapan_voice="heavy"))
    box = sd.render(dict(sc, tapan_voice="natural"))
    nat = sd.render(dict(sc, tapan_voice="natural", mix=dict(sc["mix"], room="hall")))
    assert (kit.P["tapan"], chain.P_MIX, chain.room.name) == was
    assert nat["info"]["room"] == "hall" and heavy["info"]["room"] == "box" and nat["info"]["tapan_voice"] == "natural"

    def look(r):
        from scipy.signal import butter, sosfiltfilt
        x = r["stems"]["tapan"].mean(0); i0 = int(np.argmax(np.abs(x) > 0.05 * np.abs(x).max()))
        S = np.abs(np.fft.rfft(x, 1 << 17)); fr = np.fft.rfftfreq(1 << 17, 1 / sd.FS)
        b = np.logical_and(fr > 30, fr < 80)
        top = sosfiltfilt(butter(4, [1000.0, 4000.0], "band", fs=sd.FS, output="sos"), x)
        db = lambda a, c: 10 * np.log10(np.mean(top[i0 + int(a * sd.FS):i0 + int(c * sd.FS)] ** 2) + 1e-30)
        ref = 10 * np.log10(np.mean(x[i0:i0 + int(0.3 * sd.FS)] ** 2))
        return fr[b][np.argmax(S[b])], db(0.4, 0.8) - ref

    (f0, _), (_, late0), (f1, late1) = look(heavy), look(box), look(nat)
    assert abs(f1 - f0) < 1.5
    assert late1 > late0 + 20          # the hall's tail, where the small room has died


def test_mix_keys_for_forward_hand_drums(tmp_path):
    """the hand drums' own tape and the limiter push bring a mix with raised hand drums up in loudness"""
    import pyloudnorm as pyln
    from surdum_drums.score import validate, ScoreError
    strokes = [one(0.05, "tapan", "kukuda", 7.0), one(0.05, "darabuka", "doum", 4.0), one(0.3, "darabuka", "slap", 5.0),
               one(0.55, "darabuka", "tek", 5.0, th=0.4)]
    sc = dict(seed=3, variation=1.0, tail=0.4, strokes=strokes,
              mix=dict(levels=dict(darabuka=20.0), hand_tape_db=2.0, tape_db=3.5, limiter_db=4.0, lufs=-13.0))
    validate(dict(sc))
    with pytest.raises(ScoreError):
        validate(dict(sc, mix=dict(hand_tape_db=9.0)))
    plain = sd.render(dict(sc, mix=dict(levels=dict(darabuka=20.0))))
    sd.write(plain, str(tmp_path / "take.wav"), stems_dir=str(tmp_path / "stems"))
    full = sd.mix_stems(str(tmp_path / "stems"), hand_tape_db=2.0, tape_db=3.5, limiter_db=4.0, lufs=-13.0)
    assert full["info"]["hand_tape_db"]["darabuka"] > 1.0
    m = pyln.Meter(sd.FS)
    assert m.integrated_loudness(full["mix"].T) > m.integrated_loudness(plain["mix"].T) + 1.0
    assert np.abs(full["mix"]).max() <= 1.0
    with pytest.raises(ValueError):
        sd.mix_stems(str(tmp_path / "stems"), reverb=3)
