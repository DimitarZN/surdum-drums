"""The bus compressor the tapan's parallel compression uses."""
import numpy as np
FS = 48000


def comp(x, thr_db, ratio, att=0.015, rel=0.18, knee=6.0, look=0.0):
    """a bus compressor (stereo-linked, peak detector with attack and release): what is over the threshold is turned
    down by `ratio`; the attack lets the hit itself through and holds down what follows, the release lets the tail
    come back up. Returns the signal and the largest gain reduction in dB."""
    from numba import njit
    @njit(cache=True)
    def env(a, ca, cr):
        o = np.empty_like(a); e = 0.0
        for i in range(len(a)):
            c = ca if a[i] > e else cr
            e = c * e + (1 - c) * a[i]; o[i] = e
        return o
    from scipy.ndimage import maximum_filter1d
    a = np.abs(x).max(0)
    if look > 0:                      # look-ahead: the detector sees `look` seconds ahead, so the gain is down when the hit lands
        n = int(look * FS); a = np.concatenate([maximum_filter1d(a, n, origin=-(n // 2))])
    e = env(a, np.exp(-1 / (att * FS)), np.exp(-1 / (rel * FS)))
    L = 20 * np.log10(np.maximum(e, 1e-9)); over = L - thr_db
    g = np.where(over <= -knee / 2, 0.0, np.where(over >= knee / 2, -over * (1 - 1 / ratio), -(1 - 1 / ratio) * (over + knee / 2) ** 2 / (2 * knee)))
    return x * 10 ** (g / 20), float(-g.min())
