"""Each drum renders, the same seed gives the same samples, the variation knob does what it says, bad scores are refused.
Renders are kept short (well under a second of audio each) so the suite runs in a few minutes on one core; the first run
also compiles the solver (numba caches it afterwards)."""
import numpy as np
import pytest

import surdum_drums as sd
from surdum_drums import chain, compose, renderer as R


def one(inst, stroke, v, **kw):
    return dict(t=0.05, inst=inst, stroke=stroke, v=v, **kw)


def stem(inst, events, dur):
    s, _ = R.play_drum(inst, events, dur)
    return s


@pytest.mark.parametrize("inst,stroke,v", [
    ("tapan", "kukuda", 7.5), ("tapan", "prachka", 9.0), ("massive", "kukuda", 7.0),
    ("darabuka", "doum", 4.2), ("darabuka", "tek", 5.5), ("dajre", "dum", 4.2), ("dajre", "jingle", 3.0),
])
def test_each_drum_renders_clean(inst, stroke, v):
    out = sd.render(dict(seed=1, variation=1.0, tail=0.5, mix=dict(master=False), strokes=[one(inst, stroke, v)]))
    x = out["mix"]
    assert x.shape[0] == 2 and x.shape[1] > 0.4 * sd.FS
    assert np.isfinite(x).all()
    assert np.abs(x).max() < 0.999                      # no clipping (true peak is set to -1 dB)
    st = out["stems"][inst]
    assert np.isfinite(st).all() and np.abs(st).max() > 0
    d = sd.describe_audio(x)
    assert d["clipped_samples"] == 0
    assert d["click_check"]["possible_clicks_at_s"] == []


def test_same_seed_same_samples():
    sc = dict(seed=5, variation=1.0, tail=0.4, mix=dict(master=False),
              strokes=[one("darabuka", "tek", 5.0, th=0.4), dict(t=0.25, inst="darabuka", stroke="ka", v=4.0, th=2.6)])
    a = sd.render(sc)["mix"]
    b = sd.render(sc)["mix"]
    assert np.array_equal(a, b)
    c = sd.render(dict(sc, seed=6))["mix"]
    assert not np.array_equal(a[:, :min(a.shape[1], c.shape[1])], c[:, :min(a.shape[1], c.shape[1])])


def _hits(amount, inst="darabuka", st="tek", v=5.0, seed=3):
    """the same written stroke twice in one render, 2.5 s apart so the drum is silent again before the second (its
    level just before it is more than 200 dB under the stroke); times are exact binary fractions so both land on the
    same sub-sample phase. Returns the dry stem cut into one window per stroke."""
    T = [0.0625, 2.5625]
    ev = [dict(t=t, inst=inst, st=st, v=v, j=0.0, th=0.4) for t in T]
    ev = R.humanize(ev, inst, seed, amount)
    s = stem(inst, ev, T[-1] + 0.3)
    w = int(0.25 * sd.FS)
    return [s[:, int(t * sd.FS) - 48:int(t * sd.FS) - 48 + w] for t in T]


def test_variation_zero_repeats_and_one_does_not():
    """variation is the player's hands. At 0 the hands repeat exactly; the drum's own random surface processes are
    taken out here (the fingertip ridges' flicker that makes the tarabuka's top end, darabuka.hi), because they differ
    from stroke to stroke by design whatever the hands do (measured: with it on, two teks at variation 0 are equal below
    2 kHz to -38 dB and differ above 2 kHz by up to -10 dB re peak)."""
    from surdum_drums import kit
    g = kit.P["darabuka"]["hi"]["gain"]
    try:
        kit.P["darabuka"]["hi"]["gain"] = 0.0
        a0 = _hits(0.0)
        d0 = np.abs(a0[1] - a0[0]).max() / np.abs(a0[0]).max()
        assert d0 < 10 ** (-120 / 20), 20 * np.log10(d0)
        a1 = _hits(1.0)
        d1 = np.abs(a1[1] - a1[0]).max() / np.abs(a1[0]).max()
        assert d1 > 10 ** (-20 / 20), 20 * np.log10(d1)
    finally:
        kit.P["darabuka"]["hi"]["gain"] = g


def test_validator_rejects_bad_scores():
    with pytest.raises(sd.ScoreError, match="no stroke 'boom'"):
        sd.validate(dict(strokes=[one("tapan", "boom", 5)]))
    with pytest.raises(sd.ScoreError, match="outside its playable range"):
        sd.validate(dict(strokes=[one("dajre", "tak", 6.0)]))
    with pytest.raises(sd.ScoreError, match="unknown instrument"):
        sd.validate(dict(strokes=[one("cowbell", "hit", 1.0)]))
    with pytest.raises(sd.ScoreError, match="hand cannot play"):
        sd.validate(dict(strokes=[one("tapan", "kukuda", 6), dict(t=0.10, inst="tapan", stroke="kukuda", v=6)]))
    with pytest.raises(sd.ScoreError, match="needs 'v'"):
        sd.validate(dict(strokes=[dict(t=0.1, inst="tapan", stroke="kukuda")]))
    with pytest.raises(sd.ScoreError, match="does not take 'pair'"):
        sd.validate(dict(strokes=[one("tapan", "kukuda", 6, pair=2)]))
    with pytest.raises(sd.ScoreError, match="variation"):
        sd.validate(dict(variation=3, strokes=[one("tapan", "kukuda", 6)]))
    # two hands: beater and switch together is fine (a flam), and an alias is accepted
    ok = sd.validate(dict(strokes=[one("tapan", "beater", 6), dict(t=0.037, inst="tapan", stroke="switch", v=12)]))
    assert [e["stroke"] for e in ok["strokes"]] == ["prachka", "kukuda"]


def test_two_hands_keeps_the_harder():
    s = [one("tapan", "kukuda", 4), dict(t=0.1, inst="tapan", stroke="kukuda", v=8)]
    out = compose.two_hands(s)
    assert len(out) == 1 and out[0]["v"] == 8
    sd.validate(dict(strokes=out))


def test_aksak_matches_player_timeline():
    from surdum_drums import player
    g = compose.aksak(4, "7/8", seed=9)
    ref = player.timeline(4, np.random.default_rng(9))
    assert np.allclose(np.concatenate(g), np.concatenate(ref), atol=0, rtol=0)
    g9 = compose.aksak(2, "9/8", accel=0, breath=0)
    beats = np.diff([g9[0][k] for k in compose.beat_starts("9/8")] + [g9[1][0]])
    assert abs(beats[3] / beats[1] - 1.475) < 1e-9          # the long beat a touch short of 3:2


def test_describe_score():
    sc = compose.score(compose.roll("darabuka", n=8, start=0.1, v=(1.5, 5.0)), seed=2)
    d = sd.describe_score(sc)
    assert d["strokes"] == 8 and abs(d["strokes_per_second"] - 16.6) < 0.1 and d["hand_clashes"] == 0
