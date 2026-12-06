"""The plates in this folder. Every picture is computed from the drums in this repository.

    uv run --with pillow python docs/plates/make_plates.py heads   tab-1.jpg
                                                                     the sand figures of the tapan's bass skin (its own modes)
    uv run --with pillow python docs/plates/make_plates.py strokes tab-2.jpg DIR
                                                                     every stroke, from renders in DIR: for each of the four
                                                                     scores in strokes/, `surdum-drums render strokes/X.json
                                                                     -o DIR/X.wav --stems DIR/X_stems`
    uv run --with pillow python docs/plates/make_plates.py score   tab-3.jpg score.json "Title" III "a line about it"

Needs Pillow, and two typefaces in FONT_DIR (default: fonts/ next to this file), both free digitizations by Dieter
Steffmann and not shipped here: Goudy Thirty, Frederic Goudy's round gothic of 1942, for all the text
(GoudyThirty-Light.ttf, GoudyThirty-DemiBold.ttf), and Gotische Missalschrift for the name on Tab. I
(GotischeMissalschrift.ttf). Colours: charcoal 0d0c0b, bone e8e1cf, one red c8452c."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.environ.get("FONT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"))
BG = np.array([13, 12, 11]) / 255.0
BONE = np.array([232, 225, 207]) / 255.0
RED = np.array([200, 69, 44]) / 255.0
BONE8 = (232, 225, 207)
RED8 = (200, 69, 44)
DIM8 = (136, 130, 118)
FAINT8 = (74, 70, 64)
SS = 2                                   # supersample


def font(name, px):
    f = dict(black="GotischeMissalschrift.ttf", demi="GoudyThirty-DemiBold.ttf", light="GoudyThirty-Light.ttf")[name]
    return ImageFont.truetype(os.path.join(FONT_DIR, f), int(px * SS))


def inked(img, xy, text, fnt, fill, anchor="l", amount=1.0, seed=7):
    """a title as ink on rough paper: the letters drawn, then their edges pushed about by fine noise (a displacement
    map, as a scan of old paper would give) and the ink let set. Returns the width at 1x."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    b = ImageDraw.Draw(img).textbbox((0, 0), text, font=fnt)
    pad = 12 * SS; w, h = b[2] - b[0] + 2 * pad, b[3] - b[1] + 2 * pad
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((pad - b[0], pad - b[1]), text, font=fnt, fill=255)
    a = np.asarray(m, float) / 255
    if amount > 0:
        rng = np.random.default_rng(seed)
        def field():
            n = gaussian_filter(rng.normal(0, 1, (h, w)), 1.1 * SS) * 2.2 * SS + gaussian_filter(rng.normal(0, 1, (h, w)), 4.0 * SS) * 5.0 * SS
            return n * 0.62 * SS * amount
        yy, xx = np.mgrid[0:h, 0:w].astype(float)
        a = map_coordinates(a, [yy + field(), xx + field()], order=1, mode="constant")
        a = np.clip((gaussian_filter(a, 0.55 * SS) - 0.40) / 0.2, 0, 1)
    x = xy[0] * SS - pad - (0 if anchor == "l" else (w - 2 * pad if anchor == "r" else (w - 2 * pad) / 2)); y = xy[1] * SS - pad
    img.paste(Image.new("RGBA", (w, h), tuple(fill) + (255,)), (int(x), int(y)), Image.fromarray((a * 255).astype(np.uint8)))
    return (w - 2 * pad) / SS


def title(p, xy, text, px, fill, anchor="l"):
    """a plate's title, in the text face"""
    return spaced(p.dr, xy, text, font("demi", px), fill, 1.5, anchor)


def spaced(dr, xy, text, fnt, fill, track=0.0, anchor="l"):
    """text with letterspacing (track in px at 1x); returns the width at 1x"""
    w = sum(dr.textlength(c, font=fnt) for c in text) + track * SS * (len(text) - 1)
    x, y = xy[0] * SS, xy[1] * SS
    if anchor == "r":
        x -= w
    elif anchor == "m":
        x -= w / 2
    for c in text:
        dr.text((x, y), c, font=fnt, fill=fill)
        x += dr.textlength(c, font=fnt) + track * SS
    return w / SS


class Plate:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ink = np.zeros((h * SS, w * SS))            # bone ink, 0..1 (additive, tone-mapped at the end)
        self.red = np.zeros((h * SS, w * SS))
        self.txt = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        self.dr = ImageDraw.Draw(self.txt)

    def dots(self, x, y, amount=1.0, layer="ink"):
        a = self.ink if layer == "ink" else self.red
        xi = np.round(np.asarray(x) * SS).astype(int); yi = np.round(np.asarray(y) * SS).astype(int)
        ok = (xi >= 0) & (xi < a.shape[1]) & (yi >= 0) & (yi < a.shape[0])
        np.add.at(a, (yi[ok], xi[ok]), amount if np.isscalar(amount) else np.asarray(amount)[ok])

    def save(self, path, grain=0.012, seed=3):
        from scipy.ndimage import gaussian_filter
        ink = 1 - np.exp(-gaussian_filter(self.ink, 0.6))
        red = 1 - np.exp(-gaussian_filter(self.red, 0.7))
        img = BG[None, None, :] * np.ones(ink.shape + (3,))
        img = img + (BONE - img) * ink[..., None]
        img = img + (RED - img) * red[..., None]
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
        im = Image.alpha_composite(im, self.txt).convert("RGB")
        im = im.resize((self.w, self.h), Image.LANCZOS)
        a = np.asarray(im).astype(np.float64) / 255
        rng = np.random.default_rng(seed)
        a = a + rng.normal(0, grain, a.shape[:2])[..., None]          # a little film grain, the same in all channels
        Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path, optimize=True)
        print("wrote", path, im.size)

    def line(self, pts, fill, width=1.0):
        self.dr.line([(x * SS, y * SS) for x, y in pts], fill=fill, width=max(1, int(round(width * SS))))


# ---------------------------------------------------------------------------------------------------------------------
def heads(out):
    """Tab. I: sand on the bass skin. Sand thrown on a ringing skin gathers where the skin stands still; each figure is
    one of the skin's own modes as the solver holds it (air on both sides, the skin's own unevenness). Every figure
    with lines through the centre comes as a pair, a few tenths of a hertz apart, turned against each other; the one
    drawn is the one the beater drives harder."""
    from scipy.special import jv
    from surdum_drums import kit
    d = kit.tapan()
    h = d.heads[0][0] if isinstance(d.heads[0], (tuple, list)) else d.heads[0]
    a = h["a"]
    r_hit, th_hit = kit.P["tapan"]["kukuda"]["r"], 0.0
    drv = np.abs(jv(h["m"], h["kk"] * r_hit) * np.where(h["ori"] == 0, np.cos(h["m"] * (th_hit - h["phi"])), np.sin(h["m"] * (th_hit - h["phi"]))))
    seen, order = set(), []
    for k in np.argsort(h["f"]):
        key = (int(h["m"][k]), round(float(h["j"][k]), 6))
        if key in seen:
            continue
        seen.add(key)
        tw = np.where((h["m"] == h["m"][k]) & (np.abs(h["j"] - h["j"][k]) < 1e-9))[0]
        order.append(int(tw[np.argmax(drv[tw])]))
        if len(order) == 16:
            break
    order = sorted(order, key=lambda k: h["f"][k])
    W, H = 1760, 872
    p = Plate(W, H)
    rng = np.random.default_rng(58)
    cols = 8
    x0, y0 = 64, 272
    cw = (W - 2 * x0) / cols; ch = 262
    R = 84
    for i, k in enumerate(order):
        cx = x0 + cw * (i % cols) + cw / 2; cy = y0 + ch * (i // cols) + R + 8
        m = int(h["m"][k]); kk = h["kk"][k]; ph = h["phi"][k]
        n = int((h["j"][(h["m"] == m) & (h["ori"] == h["ori"][k])] <= h["j"][k] + 1e-9).sum())
        N = 300000
        r = a * np.sqrt(rng.uniform(0, 1, N)); th = rng.uniform(0, 2 * np.pi, N)
        ang = m * (th - ph)
        f = jv(m, kk * r) * (np.cos(ang) if h["ori"][k] == 0 else np.sin(ang))
        fmax = np.abs(jv(m, kk * np.linspace(0, a, 400))).max()
        u = np.abs(f) / fmax
        keep = rng.uniform(0, 1, N) < np.exp(-(u / 0.075) ** 2) * 0.9 + 0.012        # the sand lies on the still lines
        # the skin seen from the beater's side, the beater's spot to the right of the centre
        p.dots(cx + R * r[keep] / a * np.cos(th[keep]), cy - R * r[keep] / a * np.sin(th[keep]), 0.5)
        t = np.linspace(0, 2 * np.pi, 5000)
        p.dots(cx + (R + 4) * np.cos(t), cy + (R + 4) * np.sin(t), 0.32)                 # the hoop
        t = rng.uniform(0, 2 * np.pi, 700); q = rng.uniform(0, 1, 700) ** 0.5 * 3.6
        p.dots(cx + R * r_hit / a + q * np.cos(t), cy + q * np.sin(t), 0.9, "red")       # where the beater lands
        spaced(p.dr, (cx, cy + R + 12), f"{h['f'][k]:.1f} Hz", font("light", 27), BONE8, 0.6, "m")
        spaced(p.dr, (cx, cy + R + 44), f"{m},{n}    {drv[k] / fmax * 100:.0f} %", font("light", 21), DIM8, 0.6, "m")
    inked(p.txt, (x0 - 3, 44), "Surdum Drums", font("black", 112), BONE8)       # the name alone is in blackletter
    spaced(p.dr, (x0, 172), "Tapan, tarabuka and dajre, solved from physics. No samples.", font("light", 36), BONE8, 0.6)
    spaced(p.dr, (W - x0, 48), "Tab. I", font("demi", 44), RED8, 1.5, "r")
    spaced(p.dr, (W - x0, 104), "The bass skin of the tapan", font("demi", 23), BONE8, 0.8, "r")
    spaced(p.dr, (W - x0, 134), "Its first sixteen figures in sand", font("light", 23), DIM8, 0.8, "r")
    p.line([(x0, 236), (W - x0, 236)], FAINT8 + (255,), 1)
    p.line([(x0, H - 62), (W - x0, H - 62)], FAINT8 + (255,), 1)
    spaced(p.dr, (x0, H - 46), f"Goatskin, {2 * a * 100:.0f} cm across.  {len(h['f']):,} modes kept.  The sand lies where the skin stands still.", font("light", 21), DIM8, 0.7)
    xr = W - x0 - spaced(p.dr, (W - x0, H - 46), "Where the beater lands.  The per cent: how hard it drives that figure.", font("light", 21), DIM8, 0.7, "r")
    t = rng.uniform(0, 2 * np.pi, 700); q = rng.uniform(0, 1, 700) ** 0.5 * 3.6
    p.dots(xr - 14 + q * np.cos(t), H - 32 + q * np.sin(t), 0.9, "red")
    p.save(out)


# ---------------------------------------------------------------------------------------------------------------------
def _spec(x, fs, t1, nf=96, nt=220, fmin=40.0, fmax=16000.0):
    """log-frequency picture of the first t1 seconds: [nf, nt] in dB re its own top"""
    n = int(t1 * fs); x = np.concatenate([x[:n], np.zeros(max(0, n - len(x)))])
    win = 1024; hop = max(1, (n - win) // nt)
    w = np.hanning(win)
    fr = np.fft.rfftfreq(4096, 1 / fs)
    fl = np.geomspace(fmin, fmax, nf + 1)
    S = np.zeros((nf, nt))
    xp = np.concatenate([np.zeros(win // 2), x, np.zeros(win)])
    for j in range(nt):
        seg = xp[j * hop:j * hop + win] * w
        P = np.abs(np.fft.rfft(seg, 4096)) ** 2
        for i in range(nf):
            b = (fr >= fl[i]) & (fr < fl[i + 1])
            S[i, j] = P[b].mean() if b.any() else P[np.argmin(np.abs(fr - fl[i]))]
    S = 10 * np.log10(S + 1e-20)
    return S - S.max()


NAMES = dict(tapan="Tapan", massive="Massive tapan", darabuka="Tarabuka", dajre="Dajre")
WORDS = {("tapan", "kukuda"): "beater, open", ("tapan", "kukuda_dead"): "beater, left on the skin", ("tapan", "prachka"): "switch",
         ("tapan", "prachka_tip"): "switch, the tip only", ("tapan", "prachka_buzz"): "switch, pressed in", ("massive", "kukuda"): "beater, open, 104 cm drum",
         ("darabuka", "doum"): "flat fingers, centre", ("darabuka", "tek"): "right ring finger, edge", ("darabuka", "ka"): "left hand, edge",
         ("darabuka", "slap"): "fingers whip, palm stays", ("darabuka", "ghost"): "a fingertip, lightly",
         ("dajre", "dum"): "fingers flat, centre", ("dajre", "tak"): "fingertip, the very edge", ("dajre", "slap"): "fingers land and stay",
         ("dajre", "jingle"): "a finger by one zil pair", ("dajre", "roll"): "finger roll over the zils", ("dajre", "shake"): "the frame shaken"}


def strokes(out, src):
    import soundfile as sf
    cells = []
    for inst in ("tapan", "massive", "darabuka", "dajre"):
        sc = json.load(open(os.path.join(src, inst + ".json")))
        y, fs = sf.read(os.path.join(src, inst + "_stems", inst + ".wav"))
        y = y.mean(1) if y.ndim == 2 else y
        st = sorted(sc["strokes"], key=lambda e: e["t"])
        for i, e in enumerate(st):
            t1 = st[i + 1]["t"] if i + 1 < len(st) else len(y) / fs
            a = int((e["t"] - 0.012) * fs); b = int((t1 - 0.03) * fs)
            cells.append((inst, e, y[max(a, 0):b], fs))
    W, H = 1760, 1262
    p = Plate(W, H)
    x0 = 64
    title(p, (x0 - 2, 56), "The seventeen strokes", 70, BONE8)
    spaced(p.dr, (W - x0, 48), "Tab. II", font("demi", 44), RED8, 1.5, "r")
    spaced(p.dr, (W - x0, 104), "Each stroke as the close microphone has it", font("demi", 23), BONE8, 0.8, "r")
    spaced(p.dr, (W - x0, 134), "Above, its first 120 ms.  Below, 40 Hz to 16 kHz over 600 ms.", font("light", 23), DIM8, 0.8, "r")
    p.line([(x0, 176), (W - x0, 176)], FAINT8 + (255,), 1)
    cols = 6; cw = (W - 2 * x0) / cols; ch = 336; top = 204
    layout = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, None, 11, 12, 13, 14, 15, 16]
    slot = 0
    last_inst = None
    for idx in layout:
        cx = x0 + cw * (slot % cols); cy = top + ch * (slot // cols); slot += 1
        if idx is None:
            continue
        inst, e, y, fs = cells[idx]
        w = cw - 30
        if inst != last_inst:
            spaced(p.dr, (cx, cy - 6), NAMES[inst], font("demi", 23), RED8, 1.0)
            last_inst = inst
        spaced(p.dr, (cx, cy + 24), e["stroke"].replace("_", " "), font("light", 35), BONE8, 0.6)
        spaced(p.dr, (cx, cy + 68), WORDS[(inst, e["stroke"])], font("light", 19), DIM8, 0.6)
        long = e["stroke"] in ("roll", "shake")
        tw = 0.6 if long else 0.12
        n = int(tw * fs); seg = y[:n]; pk = np.abs(y).max() + 1e-12
        wy = cy + 142; wh = 40
        nx = int(w * SS)
        edges = np.linspace(0, len(seg), nx + 1).astype(int)
        for j in range(nx):
            q = seg[edges[j]:max(edges[j + 1], edges[j] + 1)]
            if len(q) == 0:
                continue
            lo, hi = q.min() / pk, q.max() / pk
            yy = np.linspace(wy - hi * wh, wy - lo * wh, max(2, int((hi - lo) * wh * SS * 1.5)))
            p.dots(np.full(len(yy), cx + j / SS), yy, 1.6 / max(1.0, len(yy) / 10.0) + 0.16)
        S = _spec(y, fs, 0.6)
        sy = cy + 196; sh = 84
        nf, nt = S.shape
        g = np.clip((S + 66) / 66, 0, 1) ** 1.25
        rng = np.random.default_rng(idx + 7)
        M = 90000
        jj = rng.integers(0, nt, M); ii = rng.integers(0, nf, M)
        keep = rng.uniform(0, 1, M) < g[ii, jj]
        px = cx + (jj[keep] + rng.uniform(0, 1, keep.sum())) / nt * w
        py = sy + sh - (ii[keep] + rng.uniform(0, 1, keep.sum())) / nf * sh
        p.dots(px, py, 0.42)
        spaced(p.dr, (cx, sy + sh + 8), f"{e['v']:g} m/s", font("light", 21), BONE8, 0.6)
        f0 = _note(y, fs)
        if f0:
            spaced(p.dr, (cx + w, sy + sh + 8), f"note {f0:.0f} Hz", font("light", 21), DIM8, 0.6, "r")
    cx = x0 + cw * 5; cy = top + ch * 1
    spaced(p.dr, (cx, cy - 6), "How to read a cell", font("demi", 23), RED8, 1.0)
    for i, t in enumerate(("The speed is how fast the", "beater, stick or hand is", "moving when it lands.", "",
                           "The note is the strongest", "line under 400 Hz in the ring.", "", "All seventeen at variation 0,", "no plate, no master.")):
        spaced(p.dr, (cx, cy + 30 + i * 26), t, font("light", 21), DIM8, 0.5)
    p.line([(x0, H - 62), (W - x0, H - 62)], FAINT8 + (255,), 1)
    spaced(p.dr, (x0, H - 46), "Surdum Drums.  No samples: every trace on this plate came out of the solver.", font("light", 21), DIM8, 0.7)
    p.save(out)


def _note(y, fs):
    a = int(0.03 * fs); seg = y[a:a + int(1.5 * fs)]            # long enough to tell 22 Hz from 51
    if len(seg) < 2048:
        return None
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 17)); fr = np.fft.rfftfreq(1 << 17, 1 / fs)
    b = (fr > 15) & (fr < 400)
    k = np.argmax(S[b]); top = S[b][k]
    if top < 6 * np.median(S[(fr > 400) & (fr < 4000)]):
        return None
    return float(fr[b][k])


# ---------------------------------------------------------------------------------------------------------------------
LANES = [("tapan", ("kukuda", "kukuda_dead"), "Tapan, beater"), ("tapan", ("prachka", "prachka_tip", "prachka_buzz"), "Tapan, switch"),
         ("massive", None, "Massive tapan"), ("darabuka", ("doum", "slap"), "Tarabuka, bass hand"), ("darabuka", ("tek", "ka", "ghost"), "Tarabuka, fingers"),
         ("dajre", ("dum", "tak", "slap"), "Dajre, skin"), ("dajre", ("jingle", "roll", "shake"), "Dajre, zils")]


def score(out, path, name, tab="III", sub=""):
    from surdum_drums import score as S
    sc = S.validate(json.load(open(path)), hands=False)
    st = sc["strokes"]
    T = max(e["t"] for e in st) + 2.0
    W, H = 1760, 800
    p = Plate(W, H)
    x0 = 64; xl = 300; top = 208; lh = 66
    title(p, (x0 - 2, 56), name, 70, BONE8)
    spaced(p.dr, (W - x0, 48), "Tab. " + tab, font("demi", 44), RED8, 1.5, "r")
    spaced(p.dr, (W - x0, 104), f"{len(st)} strokes in {T - 2:.0f} seconds", font("demi", 23), BONE8, 0.8, "r")
    spaced(p.dr, (W - x0, 134), sub, font("light", 23), DIM8, 0.8, "r")
    p.line([(x0, 176), (W - x0, 176)], FAINT8 + (255,), 1)
    rng = np.random.default_rng(11)
    X = lambda t: xl + (W - x0 - xl) * t / T
    for li, (inst, kinds, label) in enumerate(LANES):
        y = top + lh * li + lh / 2
        spaced(p.dr, (x0, y - 2), label, font("light", 22), DIM8, 0.7)
        p.line([(xl, y + lh / 2 - 4), (W - x0, y + lh / 2 - 4)], (40, 38, 35, 255), 1)
        for e in st:
            if e["inst"] != inst or (kinds and e["stroke"] not in kinds):
                continue
            lo, hi = S.VOCAB[inst][e["stroke"]][0]
            u = (e["v"] - lo) / (hi - lo)                                  # how hard, inside the stroke's own range
            ts = [e["t"]]
            if e["stroke"] == "roll":
                ts = [e["t"] + k / e.get("rate", 16.6) for k in range(int(e.get("n", 14)))]
            if e["stroke"] == "shake":
                ts = list(np.arange(e["t"], e["t"] + e.get("dur", 0.6), 1 / (2 * e.get("f", 7.0))))
            for t in ts:
                if inst == "massive":
                    rad = 4 + 7 * u; m = 1200
                    a = rng.uniform(0, 2 * np.pi, m); q = rng.uniform(0, 1, m) ** 0.5 * rad
                    p.dots(X(t) + q * np.cos(a), y + 4 + q * np.sin(a), 0.35, "red")
                else:
                    hgt = 4 + (lh * 0.44 - 4) * u                           # a stroke is a stem; its height is its speed
                    m = int(110 + 260 * u)
                    p.dots(X(t) + rng.normal(0, 0.55, m), y + lh / 2 - 6 - rng.uniform(0, 1, m) * 2 * hgt, 0.5 + 0.4 * u)
    yb = top + lh * len(LANES) + 20
    for q in range(0, int(T) + 1, 5):
        p.line([(X(q), yb - 12), (X(q), yb - 5)], DIM8 + (255,), 1)
        spaced(p.dr, (X(q), yb - 2), f"{q // 60}:{q % 60:02d}", font("light", 20), DIM8, 0.6, "m")
    p.line([(x0, H - 62), (W - x0, H - 62)], FAINT8 + (255,), 1)
    spaced(p.dr, (x0, H - 46), "One mark per stroke.  Its height is how hard, inside that stroke's own range.  Red is the massive tapan.", font("light", 21), DIM8, 0.7)
    p.save(out)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "heads":
        heads(sys.argv[2])
    elif what == "strokes":
        strokes(sys.argv[2], sys.argv[3])
    elif what == "score":
        score(sys.argv[2], sys.argv[3], sys.argv[4], *(sys.argv[5:7]))
