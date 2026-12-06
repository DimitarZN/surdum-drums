"""Physically modelled membrane drums. No samples, no oscillators chosen by hand: every partial comes
from the geometry (radius, depth, port), the skin (mass, tension, stiffness under stretch) and the stroke
(beater mass, hardness, contact area, speed, where it lands).

Model
  heads    circular membranes, modal form: Bessel modes J_m(j_mn r/a) cos/sin(m theta), both orientations,
           split by a small fixed tension unevenness (a real head is never perfectly even)
  air      outside air adds mass to every mode (rho/k per wetted side); inside, the enclosed air is a spring
           that couples the heads through their volume change, plus an optional Helmholtz port (goblet neck),
           plus (cylindrical shells) every standing wave of the air column and across it, each coupled to the
           head modes of its own angular order through the exact overlap integral
  stretch  tension rises with the head's stretched area (Berger / Kirchhoff-Carrier), so hard hits start
           sharp and glide down
  stroke   a striker meets the head through Hunt-Crossley contacts (power-law spring with loss). A striker is
           either a lumped mass (finger, palm) or a stick: a beam hinged at the hand with its own bending modes,
           touching the skin (and optionally the hoop) at several points, so a thin switch slaps, whips and
           chatters by itself; an optional hold force keeps a striker pressed on
  loss     skin loss rising with frequency, plus the radiation damping of the modes that move net air
  mic      far-field Rayleigh integral of each head (baffled), off axis, by angular order, plus the port as a monopole

Time stepping is symplectic Euler on the modes at an oversampled rate, with the linear frequencies
pre-warped so they land exactly.
"""
import numpy as np
import numba as nb
from scipy.special import jn_zeros, jnp_zeros, jv

RHO, C = 1.2, 343.0


def make_head(a, sigma, f01_vac, Eh, jmax, t60_lo, t60_hi, f_hi, seed, wet_sides=1, nu=0.3, split=0.006, dexp=1.0, rough=0.0, radiate=False, tune=None):
    """a radius m, sigma kg/m2, f01_vac the (0,1) frequency the bare skin would have in vacuum (sets tension),
    Eh Young's modulus x thickness (N/m), jmax keeps modes with Bessel zero below it,
    t60_lo/t60_hi decay at 0 Hz and at f_hi."""
    rng = np.random.default_rng(seed)
    T = sigma * (2 * np.pi * f01_vac * a / 2.404826) ** 2
    ms, js, ori = [], [], []
    m = 0
    while True:
        nt = max(2, int((jmax - m) / np.pi) + 3)
        z = jn_zeros(m, nt)
        z = z[z < jmax]
        if len(z) == 0:
            break
        for o in ((0,) if m == 0 else (0, 1)):
            ms += [m] * len(z); js += list(z); ori += [o] * len(z)
        m += 1
    ms = np.array(ms); js = np.array(js); ori = np.array(ori)
    kk = js / a
    A = np.pi * a * a
    N = np.where(ms == 0, A * jv(1, js) ** 2, 0.5 * A * jv(ms + 1, js) ** 2)
    avol = np.where(ms == 0, 2 * A * jv(1, js) / js, 0.0)
    sig_eff = sigma + wet_sides * RHO / kk
    # fixed unevenness: orientation and detune per m, shared by the pair with opposite sign
    phi_m = rng.uniform(0, np.pi, ms.max() + 1)
    det_m = rng.normal(0, split, ms.max() + 1)
    det = np.where(ms == 0, 0.0, np.where(ori == 0, 1.0, -1.0) * det_m[ms])
    w2 = T * kk ** 2 / sig_eff * (1 + det) ** 2
    if rough:
        # A real skin is uneven (thickness, density, tension from the lacing). To first order that moves every mode's
        # frequency by its own small random amount; the lowest modes average over the whole skin and barely move.
        # Without it the modes of a perfect circle are evenly spaced (1.306 x f01) and a hit ricochets between centre
        # and rim in step, a pitched ricochet that no real drum has.
        w2 = w2 * (1 + np.random.default_rng(seed + 1000).normal(0, rough, len(js)) * np.clip((js - 2.6) / 5.0, 0.0, 1.0)) ** 2
    if tune:
        # single modes read off a real drum where they sit away from the perfect circle's: {(m, n): frequency ratio}
        for (tm, tn), fac in tune.items():
            for o in (0, 1):
                ks = np.where((ms == tm) & (ori == o))[0]
                if len(ks) >= tn:
                    w2[ks[np.argsort(js[ks])[tn - 1]]] *= fac ** 2
    f = np.sqrt(w2) / (2 * np.pi)
    s_lo, s_hi = 6.91 / t60_lo, 6.91 / t60_hi
    damp_mat = s_lo + (s_hi - s_lo) * np.minimum(f / f_hi, 4.0) ** dexp
    # axisymmetric modes pump air: monopole radiation into a half space takes energy out, R = rho w^2 a_vol^2 / (2 pi c)
    damp = damp_mat + RHO * w2 * avol ** 2 / (4 * np.pi * C * sig_eff * N)
    if radiate:
        # Sound radiated by every mode, not only the ones that pump air: far field of the mode shape set in a wall
        # (Rayleigh integral), power integrated over the half space. For small drums this is what kills the (1,1)
        # "rocking" mode quickly and lets the (2,1) ring, as measured on a real darbuka (0.08 s against 0.35 s).
        th = (np.arange(200) + 0.5) / 200 * np.pi / 2
        k = np.sqrt(w2) / C
        be = k[:, None] * np.sin(th)[None, :]
        al = kk[:, None]
        I = -a * al * jv(ms[:, None] - 1, al * a) * jv(ms[:, None], be * a) / (al ** 2 - be ** 2 + 1e-9)
        R = RHO * C * k ** 2 * np.where(ms == 0, 2 * np.pi, np.pi) * (I ** 2 * np.sin(th)[None, :]).sum(1) * (th[1] - th[0])
        damp = damp_mat + R / (2 * sig_eff * N)
    return dict(a=a, A=A, sigma=sigma, T=T, m=ms, j=js, ori=ori, kk=kk, N=N, avol=avol, M=sig_eff * N,
                w2=w2, f=f, damp=damp, damp_mat=damp_mat, phi=phi_m[ms], wNL=kk ** 2 * N, CNL=Eh / (2 * A * (1 - nu ** 2) * T))


def shape(h, r, th):
    ang = h["m"] * (th - h["phi"])
    return jv(h["m"], h["kk"] * r) * np.where(h["ori"] == 0, np.cos(ang), np.sin(ang))


def contact_weights(h, pts, rc):
    """pts: list of (r, theta); rc contact disc radius."""
    x = h["kk"] * rc
    jinc = np.where(x > 1e-9, 2 * jv(1, x) / np.maximum(x, 1e-9), 1.0)
    return np.mean([shape(h, r, th) for r, th in pts], axis=0) * jinc


MMAX = 10   # angular orders that reach the mic; higher ones cancel themselves long before audio wavelengths


def mic_weights(h, phi, R, sign):
    """Far-field pressure of a baffled head, mic at azimuth phi (Rayleigh integral, closed form via Lommel, taken in
    the limit where waves on the skin are much slower than sound, which holds for every mode here).
    Mode k of angular order m contributes  w_k * [ i^m J_m(w a sin(th) / c) ] applied to its acceleration:
    w_k is returned here, the bracket is one filter per order m, applied in render(). On axis only m = 0 survives
    and the pressure is the head's volume acceleration."""
    a = h["a"]; al = h["kk"]; m = h["m"]
    ang = m * (phi - h["phi"])
    return sign * RHO / (2 * np.pi * R) * 2 * np.pi * a * jv(m + 1, al * a) / al * np.where(h["ori"] == 0, np.cos(ang), np.sin(ang))


def cavity_modes(a, L, fmax, Q=40.0):
    """Standing waves of the air in a rigid cylinder (radius a, length L) below fmax, the uniform one excluded
    (that one is the lumped spring). Returns dicts of arrays: m, gam (zero of J_m'), n (axial), ori, w, Lam."""
    out = dict(m=[], gam=[], n=[], ori=[])
    m = 0
    while True:
        gs = ([0.0] if m == 0 else []) + list(jnp_zeros(m, 40))
        gs = [g for g in gs if C * g / (2 * np.pi * a) < fmax]
        if not gs:
            break
        for g in gs:
            n = 0
            while C / (2 * np.pi) * np.hypot(g / a, n * np.pi / L) < fmax:
                if not (m == 0 and g == 0.0 and n == 0):
                    for o in ((0,) if m == 0 else (0, 1)):
                        out["m"].append(m); out["gam"].append(g); out["n"].append(n); out["ori"].append(o)
                n += 1
        m += 1
    cm = {k: np.array(v) for k, v in out.items()}
    cm["w"] = C * np.hypot(cm["gam"] / a, cm["n"] * np.pi / L)
    g = np.maximum(cm["gam"], 1e-9)
    rad = np.where(cm["gam"] == 0, a * a / 2, a * a / 2 * (1 - cm["m"] ** 2 / g ** 2) * jv(cm["m"], cm["gam"]) ** 2)
    cm["Lam"] = rad * np.where(cm["m"] == 0, 2 * np.pi, np.pi) * np.where(cm["n"] == 0, L, L / 2)
    cm["sig"] = cm["w"] / (2 * Q)
    return cm


def cavity_coupling(cm, heads, shead, L, prune=0.04):
    """For every air mode, the head modes it talks to: (head, mode, coefficient), with coefficient =
    -s_h * cos(n pi x_h / L) * integral(psi_N * Phi_k dA). The same number is used both ways (skin pushes air,
    air pushes skin), which is what keeps the coupling from making or losing energy."""
    ptr = [0]; hh = []; kk = []; cc = []
    for N in range(len(cm["m"])):
        m, g, n, o = cm["m"][N], cm["gam"][N], cm["n"][N], cm["ori"][N]
        ent = []
        for hi, h in enumerate(heads):
            a = h["a"]
            ks = np.where(h["m"] == m)[0]
            j = h["j"][ks]
            rad = a * a * (jv(1, j) / j if (m == 0 and g == 0) else j * jv(m + 1, j) * jv(m, g) / (j * j - g * g))
            if m == 0:
                ang = np.full(len(ks), 2 * np.pi)
            else:
                ph = m * h["phi"][ks]; ho = h["ori"][ks]
                ang = np.pi * np.where(o == 0, np.where(ho == 0, np.cos(ph), -np.sin(ph)), np.where(ho == 0, np.sin(ph), np.cos(ph)))
            ax = 1.0 if shead[hi] < 0 else float((-1) ** n)       # head at x = 0 (shrinks the cavity on +) or at x = L
            co = -shead[hi] * ax * ang * rad
            ent += [(hi, int(k), float(c_)) for k, c_ in zip(ks, co)]
        if ent:
            mx = max(abs(e[2]) for e in ent)
            ent = [e for e in ent if abs(e[2]) > prune * mx]
        for e in ent:
            hh.append(e[0]); kk.append(e[1]); cc.append(e[2])
        ptr.append(len(hh))
    return np.array(ptr, np.int64), np.array(hh, np.int64), np.array(kk, np.int64), np.array(cc)


def lumped(mass, K, alpha, lam, v0, hold=0.0, hold_s=0.0, rough=0.0, rough_hz=6000.0):
    """finger, palm or any striker that is just a mass. rough: how much the contact force flickers while the two
    surfaces close on each other (skin on skin is not a smooth spring), as a share of the force; rough_hz its band."""
    return dict(S=np.ones((1, 1)), Mg=np.array([mass]), Kg=np.zeros(1), Dg=np.zeros(1), gv0=np.array([v0]), g0=np.zeros(1),
                K=K, al=alpha, lam=lam, hold=hold, hold_s=hold_s, rigid=np.zeros(1, bool), rough=rough, rough_hz=rough_hz)


def stick(length, diam, E, rho, xs, tip_speed, tilt=0.0, tip_mass=0.0, nb=10, K=2e6, alpha=1.5, lam=0.15, t60=0.05,
          hold=0.0, hold_s=0.0, rigid=None, rough=0.0, rough_hz=6000.0, sound=1.0, gap=None):
    """A rod hinged at the hand: rigid swing plus the bending modes of a pinned-free beam.
    xs: distances from the hand of the points that can touch. tilt (rad): how far from flat it lands, + = tip first.
    hold: torque-equivalent force at the tip (N) pressing it on. rigid: which contact points are hoop, not skin."""
    xs = np.asarray(xs, float)
    rA = rho * np.pi * diam ** 2 / 4
    kap = diam / 4 * np.sqrt(E / rho)
    bL = np.array([3.9266, 7.0686, 10.2102, 13.3518] + [(i + 0.25) * np.pi for i in range(5, 40)])[:nb]
    x = np.linspace(0, length, 400)
    def phi(b, xx):
        return np.sin(b * xx / length) + np.sin(b) / np.sinh(b) * np.sinh(b * xx / length)
    S = np.zeros((len(xs), nb + 1)); Mg = np.zeros(nb + 1); Kg = np.zeros(nb + 1); Dg = np.zeros(nb + 1)
    S[:, 0] = xs / length                       # coordinate 0 = tip travel of the rigid swing
    Mg[0] = rA * length / 3 + tip_mass
    for i, b in enumerate(bL):
        S[:, i + 1] = phi(b, xs)
        Mg[i + 1] = rA * np.trapezoid(phi(b, x) ** 2, x) + tip_mass * phi(b, length) ** 2
        w = (b / length) ** 2 * kap * np.sqrt(rA * np.trapezoid(phi(b, x) ** 2, x) / Mg[i + 1])
        Kg[i + 1] = Mg[i + 1] * w * w
        Dg[i + 1] = 6.91 / t60 * (1 + w / 6000.0)
    gv0 = np.zeros(nb + 1); gv0[0] = tip_speed
    # The stick is heard too: wood shaken sideways through the air pushes it aside (a dipole). Per unit of each
    # coordinate's acceleration it moves the air of twice the rod's own volume (a cylinder moving sideways), times how
    # much of the rod goes one way in that shape, plus 1.5 x the knob's volume. This is the "tock" of wood on skin.
    Ar = np.pi * diam ** 2 / 4; Vk = tip_mass / rho
    rad = np.zeros(nb + 1)
    rad[0] = RHO * (2 * Ar * length / 2 + 1.5 * Vk)
    for i, b in enumerate(bL):
        rad[i + 1] = RHO * (2 * Ar * np.trapezoid(phi(b, x), x) + 1.5 * Vk * phi(b, length))
    return dict(S=S, Mg=Mg, Kg=Kg, Dg=Dg, gv0=gv0, g0=tilt * (length - xs) + (0.0 if gap is None else np.asarray(gap, float)), K=K, al=alpha, lam=lam,
                hold=hold, hold_s=hold_s, rigid=np.zeros(len(xs), bool) if rigid is None else np.asarray(rigid, bool), rough=rough, rough_hz=rough_hz,
                rad=rad * sound, ring_s=2.5 * t60)


@nb.njit(cache=True, fastmath=True)
def _run(nsteps, dt, nk, Om2, edamp, Minv, wNL, CNL, avol, shead, Rout, grp, NG, cav, pS, pM, pR, pOut, prk, prsp, prpp,
         cptr, chead, cmode, ccoef, cw2, cdamp, csrc, rdh, rdk, rdD,
         ev_t, ev_head, ev_dir, ev_nc, ev_nb, ev_W, ev_S, ev_Mg, ev_Kg, ev_Dg, ev_gv0, ev_g0, ev_rigid,
         ev_K, ev_al, ev_lam, ev_hold, ev_holdn, out, stats, trace,
         nD, nfs, nfW, nfsum, osd, nke, k_m, ewc, ews, eout, fout, ev_rough, ev_rbw, ev_rad, ev_ringn, sout, cout, ev_holdr):
    H = nk.shape[0]
    vp = np.zeros((H, Om2.shape[1]))
    NE = eout.shape[0] // H
    rz = np.zeros(16); rseed = np.uint64(88172645463325252)
    Kmax = Om2.shape[1]
    NCV = cw2.shape[0]
    NRD = rdh.shape[0]
    q = np.zeros((H, Kmax)); v = np.zeros((H, Kmax)); fc = np.zeros((H, Kmax))
    P = np.zeros(NCV); Rr = np.zeros(NCV)
    g = np.ones(H)
    osum = np.zeros(NG + 1)
    xi = 0.0; vxi = 0.0
    E = ev_t.shape[0]
    MAXA = 16
    NCM = ev_W.shape[1]; NBM = ev_S.shape[2]
    act = np.full(MAXA, -1)
    gq = np.zeros((MAXA, NBM)); gv = np.zeros((MAXA, NBM)); F = np.zeros((MAXA, NCM)); t0 = np.zeros(MAXA, np.int64)
    lc = np.zeros(MAXA, np.int64)
    Fg = np.zeros(NBM)
    th_ = np.zeros(64, np.int64); te_ = np.zeros(64, np.int64); tc_ = np.zeros(64, np.int64); tf_ = np.zeros(64)
    tmax = int(0.3 / dt)
    nxt = 0
    for n in range(nsteps):
        while nxt < E and ev_t[nxt] <= n:
            for s in range(MAXA):
                if act[s] < 0:
                    act[s] = nxt; t0[s] = n; lc[s] = 0
                    h = ev_head[nxt]
                    best = 1e30
                    for c in range(ev_nc[nxt]):
                        u = 0.0
                        if not ev_rigid[nxt, c]:
                            for k in range(nk[h]):
                                u += ev_W[nxt, c, k] * q[h, k]
                        val = (ev_dir[nxt] * u + ev_g0[nxt, c]) / ev_S[nxt, c, 0]
                        if val < best:
                            best = val
                        F[s, c] = 0.0
                    for i in range(ev_nb[nxt]):
                        gq[s, i] = 0.0; gv[s, i] = ev_gv0[nxt, i]
                    gq[s, 0] = best                 # the first point to arrive starts exactly at the skin
                    break
            nxt += 1
        # stretch
        for h in range(H):
            s_ = 0.0
            for k in range(nk[h]):
                s_ += wNL[h, k] * q[h, k] * q[h, k]
            g[h] = 1.0 + CNL[h] * s_
        # enclosed air: the uniform pressure
        dV = pS * xi
        for h in range(H):
            s_ = 0.0
            for k in range(nk[h]):
                s_ += avol[h, k] * q[h, k]
            dV += shead[h] * s_
        p = -cav * dV
        # enclosed air: standing waves
        for N in range(NCV):
            s_ = 0.0
            for i in range(cptr[N], cptr[N + 1]):
                s_ += ccoef[i] * v[chead[i], cmode[i]]
            P[N] = P[N] * cdamp[N] + dt * (csrc[N] * s_ - cw2[N] * Rr[N])
            Rr[N] += dt * P[N]
            for i in range(cptr[N], cptr[N + 1]):
                fc[chead[i], cmode[i]] -= ccoef[i] * P[N]
        # low modes of a two-headed drum radiate together: what counts is the air the pair moves in total
        for i in range(NRD):
            s_ = 0.0
            for j in range(NRD):
                s_ += rdD[i, j] * v[rdh[j], rdk[j]]
            fc[rdh[i], rdk[i]] -= s_
        if prk >= 0:                        # skin and neck air radiate as one source (see Drum.__init__)
            fc[0, prk] -= prsp * vxi
        # strikers
        for s in range(MAXA):
            e = act[s]
            if e < 0:
                continue
            h = ev_head[e]
            nb_ = ev_nb[e]
            for i in range(nb_):
                Fg[i] = 0.0
            ftot = 0.0; dmax = -1.0
            for c in range(ev_nc[e]):
                u = 0.0; ud = 0.0
                if not ev_rigid[e, c]:
                    for k in range(nk[h]):
                        u += ev_W[e, c, k] * q[h, k]; ud += ev_W[e, c, k] * v[h, k]
                    u *= ev_dir[e]; ud *= ev_dir[e]
                y = -ev_g0[e, c]; yd = 0.0
                for i in range(nb_):
                    y += ev_S[e, c, i] * gq[s, i]; yd += ev_S[e, c, i] * gv[s, i]
                d = y - u
                f = 0.0
                if d > 0.0:
                    f = ev_K[e] * d ** ev_al[e] * (1.0 + ev_lam[e] * (yd - ud))
                    if ev_rough[e] > 0.0:
                        cr = max(yd - ud, 0.0)                 # only while the surfaces are still closing on each other
                        f *= 1.0 + ev_rough[e] * rz[s] * cr / (cr + 0.5)
                    if f < 0.0:
                        f = 0.0
                F[s, c] = f
                ftot += f
                if d > dmax:
                    dmax = d
                for i in range(nb_):
                    Fg[i] -= ev_S[e, c, i] * f
            if ev_rough[e] > 0.0:
                # surface roughness: while two rough surfaces are pressed together the force flickers (a band of noise)
                rseed ^= rseed << np.uint64(13); rseed ^= rseed >> np.uint64(7); rseed ^= rseed << np.uint64(17)
                u01 = float(rseed >> np.uint64(11)) / 9007199254740992.0
                rz[s] += ev_rbw[e] * ((u01 - 0.5) * 3.4641 / np.sqrt(ev_rbw[e] / (2.0 - ev_rbw[e])) - rz[s])
            fout[h, n // osd] += ftot / osd
            el = n - t0[s]
            if el < ev_holdn[e]:
                # st "hold_ramp_s", absent = 0 = a step, as before: a hand settling on the skin presses
                # with a force that builds over a few ms; a step at the touch rings the finger on the skin
                Fg[0] += ev_hold[e] * (min(1.0, el / ev_holdr[e]) if ev_holdr[e] > 0 else 1.0)
            srad = 0.0
            for i in range(nb_):
                gvn = gv[s, i] * (1.0 - ev_Dg[e, i] * dt) + dt * (Fg[i] - ev_Kg[e, i] * gq[s, i]) / ev_Mg[e, i]
                srad += ev_rad[e, i] * (gvn - gv[s, i])
                gv[s, i] = gvn
                gq[s, i] += dt * gvn
            sout[h, n // osd] += srad / (dt * osd)          # the striker's own sound: its air-moving acceleration
            if ftot > stats[e, 0]:
                stats[e, 0] = ftot
            if ftot > 0.0:
                stats[e, 1] += dt
                stats[e, 3] = el * dt
                lc[s] = el
            if dmax > stats[e, 2]:
                stats[e, 2] = dmax
            # a stick that has left the skin is followed a little longer: it is still ringing
            if (ftot == 0.0 and gv[s, 0] < 0.0 and el >= ev_holdn[e] and el > 8 and el - lc[s] >= ev_ringn[e]) or el > tmax + ev_holdn[e]:
                act[s] = -1
                for c in range(ev_nc[e]):
                    F[s, c] = 0.0
        # skin contacts that carry force right now
        ntouch = 0
        for s in range(MAXA):
            e = act[s]
            if e >= 0:
                for c in range(ev_nc[e]):
                    if F[s, c] > 0.0 and not ev_rigid[e, c] and ntouch < 64:
                        th_[ntouch] = ev_head[e]; te_[ntouch] = e; tc_[ntouch] = c; tf_[ntouch] = ev_dir[e] * F[s, c]
                        ntouch += 1
        # modes
        for h in range(H):
            for j in range(NG + 1):
                osum[j] = 0.0
            for k in range(nk[h]):
                a_ = -Om2[h, k] * g[h] * q[h, k] + Minv[h, k] * (p * shead[h] * avol[h, k] + fc[h, k])
                fc[h, k] = 0.0
                for i in range(ntouch):
                    if th_[i] == h:
                        a_ += Minv[h, k] * tf_[i] * ev_W[te_[i], tc_[i], k]
                vn = v[h, k] * edamp[h, k] + dt * a_
                osum[grp[h, k]] += Rout[h, k] * (vn - v[h, k]) / dt
                v[h, k] = vn
                q[h, k] += dt * vn
            for j in range(NG):
                out[h * NG + j, n] = osum[j]
            trace[h, n] = g[h]
            if nD[h] > 0 and (n % nfs) == nfs - 1:
                # close mic: the skin is cut into rings of equal distance from the mic, each ring arrives one step later
                io = n // nfs
                for d_ in range(nD[h]):
                    s_ = 0.0
                    for k in range(nk[h]):
                        s_ += nfW[h, d_, k] * (v[h, k] - vp[h, k])
                    nfsum[h, io + d_] += s_ / (nfs * dt)
                for k in range(nk[h]):
                    vp[h, k] = v[h, k]
            if NE > 0 and (n % osd) == osd - 1:
                # what the skin's edge does to the hoop, by how many waves go round the rim (cos and sin part)
                io = n // osd
                for k in range(nke[h]):
                    eout[h * NE + 2 * (k_m[h, k]), io] += ewc[h, k] * q[h, k]
                    eout[h * NE + 2 * (k_m[h, k]) + 1, io] += ews[h, k] * q[h, k]
        ax = (p * pS - (pR + prpp) * vxi - (prsp * v[0, prk] if prk >= 0 else 0.0)) / pM
        vxi += dt * ax
        xi += dt * vxi
        s_ = pOut * ax
        for N in range(NCV):                 # air modes heard directly (an open end): cout = pressure at the mic per unit of the mode's pressure
            s_ += cout[N] * P[N]
        out[H * NG, n] = s_


class Drum:
    def __init__(self, heads, volume, port=None, cavity=None, free=0, fs=48000, os=4, leak=None):
        """heads: list of (head_dict, shead) where shead = -1 if +displacement shrinks the cavity, +1 if it grows.
        port: dict(S, L, Q) for a Helmholtz neck, or None for a closed shell.
        cavity: dict(a, L, fmax, Q) to add the standing waves of a cylindrical air space, or None.
        free: for a two-headed drum standing in open air, the number of lowest axisymmetric modes per head whose
        radiation loss is worked out for the pair. When both skins move the same way the drum pumps no net air, so
        that mode barely radiates and rings long (a dipole); when they breathe against each other it radiates hard."""
        self.heads = [h for h, _ in heads]
        self.shead = np.array([s for _, s in heads], float)
        self.V = volume
        self.cav = RHO * C * C / volume
        self.port = port
        self.fs, self.os = fs, os
        self.dt = 1.0 / (fs * os)
        self.mics = [np.zeros(len(h["j"])) for h in self.heads]
        self.mic_th = [0.0 for _ in self.heads]
        self.events = []
        self.rd = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 0)))
        if free and len(self.heads) == 2 and not port:
            rh, rk, M, w2, b = [], [], [], [], []
            for hi, h in enumerate(self.heads):
                ks = np.where(h["m"] == 0)[0][:free]
                rh += [hi] * len(ks); rk += list(ks); M += list(h["M"][ks]); w2 += list(h["w2"][ks])
                b += list(self.shead[hi] * h["avol"][ks])
            M = np.array(M); w2 = np.array(w2); b = np.array(b)
            Mi = 1 / np.sqrt(M)
            ev, E = np.linalg.eigh(Mi[:, None] * (np.diag(M * w2) + self.cav * np.outer(b, b)) * Mi[None, :])
            cn = RHO * np.maximum(ev, 0) / (4 * np.pi * C) * (b @ (Mi[:, None] * E)) ** 2     # free space, compact source
            self.rad_only = 6.91 / np.maximum(cn / 2, 1e-9)
            if leak:
                # optional `leak`, flow resistance in Pa s / m3 of the way air gets out of the closed body;
                # None = airtight, as before. A rope-laced head is lapped over the bearing edge, not glued: when the
                # skins breathe against each other the pressure inside pushes air out through the lapping and back. A
                # resistive leak R takes p^2 / R; per coupled mode that is a loss cav^2 (b.phi)^2 / (R w^2): only the
                # modes that change the volume (the breathing one at ~108 Hz) lose, the note (both skins one way, volume
                # nearly constant) hardly. Its spring (stiffness) is ignored: R is large, w R / cav >> 1.
                cn = cn + self.cav ** 2 * (b @ (Mi[:, None] * E)) ** 2 / (leak * np.maximum(ev, 1.0))
            Ms = np.sqrt(M)
            self.rd = (np.array(rh, np.int64), np.array(rk, np.int64), (Ms[:, None] * E) @ np.diag(cn) @ (E.T * Ms[None, :]))
            self.rad_info = (np.sqrt(np.maximum(ev, 0)) / (2 * np.pi), 6.91 / np.maximum(cn / 2, 1e-9))    # Hz, T60 from radiation alone
        self.prad = (-1, 0.0, 0.0)
        self.near = {}            # head -> (weights per delay ring, delay of the first ring in s)
        self.ME = -1              # hoop force is recorded up to this many waves round the rim (-1 = not recorded)
        if cavity:
            self.cm = cavity_modes(cavity["a"], cavity["L"], cavity["fmax"], cavity.get("Q", 40.0))
            self.cc = cavity_coupling(self.cm, self.heads, self.shead, cavity["L"])
        else:
            self.cm = None
            self.cc = (np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))

    def port_radiation(self):
        """Goblet drum: the skin's first round mode and the air in the neck move as one system with two notes (the bass
        and a higher one). What each note radiates depends on the air the two push in total at THAT note's frequency;
        a fixed loss on the skin alone would kill the bass (the skin moves a lot in it) or let the upper note ring.
        Builds the 2x2 loss matrix for (skin mode, neck air) from the two coupled notes; call after the neck is set."""
        h = self.heads[0]; k = int(np.where(h["m"] == 0)[0][0])
        M = np.array([h["M"][k], RHO * self.port["S"] * self.port["L"]]); w2 = np.array([h["w2"][k], 0.0])
        b = np.array([self.shead[0] * h["avol"][k], self.port["S"]])
        Mi = 1 / np.sqrt(M)
        ev, E = np.linalg.eigh(Mi[:, None] * (np.diag(M * w2) + self.cav * np.outer(b, b)) * Mi[None, :])
        cn = RHO * np.maximum(ev, 0) / (4 * np.pi * C) * (b @ (Mi[:, None] * E)) ** 2
        Ms = np.sqrt(M)
        D = (Ms[:, None] * E) @ np.diag(cn) @ (E.T * Ms[None, :])
        self.rd = (np.array([0], np.int64), np.array([k], np.int64), D[:1, :1].copy())
        self.prad = (k, float(D[0, 1]), float(D[1, 1]))
        self.rad_info = (np.sqrt(np.maximum(ev, 0)) / (2 * np.pi), 6.91 / np.maximum(cn / 2, 1e-9))
        return self.rad_info

    def mic(self, head, th_deg=15.0, phi=0.6, R=0.4):
        # outward volume acceleration: +displacement of a cavity-shrinking head moves air inward
        self.mics[head] = mic_weights(self.heads[head], phi, R, self.shead[head])
        self.mic_th[head] = np.radians(th_deg)

    def mic_close(self, head, off=0.08, height=0.2, phi=0.5, keep_level=True):
        """A close mic: `height` above the skin, `off` from its centre toward azimuth phi. Each mode is weighted by
        what it sends to that point (Rayleigh integral over the skin, travel-time differences across the skin
        ignored, good to about 1 kHz). The far-field mic of mic() cancels the high rim modes almost completely, which
        a mic at a hand's width does not: those are the modes a tek rings on."""
        h = self.heads[head]; a = h["a"]
        r = (np.arange(48) + 0.5) / 48 * a; th = (np.arange(96) + 0.5) / 96 * 2 * np.pi
        Rg, Tg = np.meshgrid(r, th, indexing="ij")
        dist = np.sqrt((Rg * np.cos(Tg) - off * np.cos(phi)) ** 2 + (Rg * np.sin(Tg) - off * np.sin(phi)) ** 2 + height ** 2)
        g = (Rg / dist * (a / 48) * (2 * np.pi / 96)).ravel()
        w = np.zeros(len(h["j"]))
        for k in range(len(w)):
            ang = h["m"][k] * (Tg - h["phi"][k])
            w[k] = ((jv(h["m"][k], h["kk"][k] * Rg) * (np.cos(ang) if h["ori"][k] == 0 else np.sin(ang))).ravel() * g).sum()
        w *= self.shead[head] * RHO / (2 * np.pi)
        if keep_level and np.abs(self.mics[head]).max() > 0:
            k0 = int(np.where(h["m"] == 0)[0][0]); w *= self.mics[head][k0] / w[k0]     # same level for the first round mode
        self.mics[head] = w
        self.close = getattr(self, "close", set()) | {head}

    def mic_near(self, head, off=0.07, height=0.25, phi=0.5, nfs=2, nr=150, nth=360):
        """A mic close to the skin, done exactly (for a skin set in a wall): the pressure at the mic is the sum over
        the whole skin of its acceleration, each spot heard later and weaker the further it is from the mic. The skin
        is cut into rings of equal distance, one output step (nfs engine steps) apart. Unlike the far mic this one
        hears the modes that wobble round the rim, the ones an edge stroke rings on. off, height in m."""
        h = self.heads[head]; a = h["a"]
        r = (np.arange(nr) + 0.5) / nr * a; th = (np.arange(nth) + 0.5) / nth * 2 * np.pi
        Rg, Tg = np.meshgrid(r, th, indexing="ij")
        dist = np.sqrt((Rg * np.cos(Tg) - off * np.cos(phi)) ** 2 + (Rg * np.sin(Tg) - off * np.sin(phi)) ** 2 + height ** 2).ravel()
        dS = (Rg * (a / nr) * (2 * np.pi / nth)).ravel()
        step = C * nfs * self.dt
        x = (dist - dist.min()) / step
        D = int(np.ceil(x.max())) + 2
        i0 = np.floor(x).astype(int); fr = x - i0
        G = np.zeros((len(x), D))
        G[np.arange(len(x)), i0] = dS / dist * (1 - fr); G[np.arange(len(x)), i0 + 1] = dS / dist * fr
        # the skin shapes are J_m(k r) x cos/sin(m theta): do the theta sum once by FFT, then one Bessel column per mode
        Fm = np.conj(np.fft.rfft(G.reshape(nr, nth, D), axis=1))             # [r, m, d] = sum over theta of G e^{+i m theta}
        K = len(h["j"]); W = np.zeros((D, K))
        for k in range(K):
            m = int(h["m"][k])
            z = (jv(m, h["kk"][k] * r)[:, None] * Fm[:, m, :]).sum(0) * np.exp(-1j * m * h["phi"][k])
            W[:, k] = z.real if h["ori"][k] == 0 else z.imag
        self.near[head] = (W * self.shead[head] * RHO / (2 * np.pi), nfs, float(dist.min() / C))

    def hoop(self, ME=8):
        """record the force the skins put on their hoops, up to ME waves round the rim (what drives the shell)"""
        self.ME = ME

    def strike(self, t, head, striker, pts, rc):
        """pts: one (r/a, theta) per contact point of the striker (a list of lists averages several spots into one
        contact). A stroke lands from outside, so it pushes a cavity-shrinking head in +."""
        h = self.heads[head]
        W = []
        for i, p in enumerate(pts):
            if striker["rigid"][i]:
                W.append(np.zeros(len(h["j"])))
            else:
                grp = p if isinstance(p, list) else [p]
                W.append(contact_weights(h, [(r * h["a"], th) for r, th in grp], rc[i] if isinstance(rc, (list, tuple)) else rc))
        self.events.append(dict(t=t, head=head, dir=-self.shead[head], W=np.array(W), st=striker))

    def hit(self, t, head, pts, rc, mass, K, alpha, lam, v0, hold=0.0, hold_s=0.0):
        """lumped mass on one contact patch (pts are averaged)"""
        self.strike(t, head, lumped(mass, K, alpha, lam, v0, hold, hold_s), [list(pts)], rc)

    def linear_modes(self, fmax=2000.0):
        """Eigenfrequencies of the coupled linear system (axisymmetric head modes + all the air they talk to + port):
        the answer key for the solver."""
        idx = [(hi, np.where(h["m"] == 0)[0]) for hi, h in enumerate(self.heads)]
        off = np.cumsum([0] + [len(ix) for _, ix in idx])
        M = np.concatenate([self.heads[hi]["M"][ix] for hi, ix in idx])
        w2 = np.concatenate([self.heads[hi]["w2"][ix] for hi, ix in idx])
        b = np.concatenate([self.shead[hi] * self.heads[hi]["avol"][ix] for hi, ix in idx])
        if self.port:
            M = np.append(M, RHO * self.port["S"] * self.port["L"]); w2 = np.append(w2, 0.0); b = np.append(b, self.port["S"])
        nq = len(M)
        Kmat = np.diag(M * w2) + self.cav * np.outer(b, b)
        ptr, ch, ck, cc = self.cc
        cmN = [N for N in range(len(ptr) - 1) if self.cm is not None and self.cm["m"][N] == 0]
        nc = len(cmN)
        Cm = np.zeros((nc, nq))
        for r_, N in enumerate(cmN):
            for i in range(ptr[N], ptr[N + 1]):
                hi = ch[i]; pos = np.where(idx[hi][1] == ck[i])[0]
                if len(pos):
                    Cm[r_, off[hi] + pos[0]] = cc[i]
        A = np.zeros((2 * nq + 2 * nc, 2 * nq + 2 * nc))
        A[:nq, nq:2 * nq] = np.eye(nq)
        A[nq:2 * nq, :nq] = -Kmat / M[:, None]
        if nc:
            w2c = self.cm["w"][cmN] ** 2; src = RHO * C * C / self.cm["Lam"][cmN]
            A[nq:2 * nq, 2 * nq + nc:] = -Cm.T / M[:, None]                 # air pushes skin
            A[2 * nq:2 * nq + nc, 2 * nq + nc:] = np.eye(nc)                 # R' = P
            A[2 * nq + nc:, 2 * nq:2 * nq + nc] = -np.diag(w2c)              # P' = -w^2 R + src * C v
            A[2 * nq + nc:, nq:2 * nq] = src[:, None] * Cm
        f = np.abs(np.linalg.eigvals(A).imag) / (2 * np.pi)
        f = np.unique(np.round(f[(f > 1) & (f < fmax)], 2))
        return f

    def render(self, dur):
        H = len(self.heads)
        Kmax = max(len(h["j"]) for h in self.heads)
        dt = self.dt
        def pad(key, fn=lambda x, h: x):
            o = np.zeros((H, Kmax))
            for i, h in enumerate(self.heads):
                o[i, :len(h["j"])] = fn(h[key], h)
            return o
        Om2 = pad("w2", lambda x, h: (4 / dt ** 2) * np.sin(np.sqrt(x) * dt / 2) ** 2)
        edamp = pad("damp", lambda x, h: np.exp(-2 * x * dt))
        for h_, k_ in zip(self.rd[0], self.rd[1]):
            edamp[h_, k_] = np.exp(-2 * self.heads[h_]["damp_mat"][k_] * dt)
        Minv = pad("M", lambda x, h: 1 / x)
        wNL = pad("wNL"); avol = pad("avol")
        Rout = np.zeros((H, Kmax)); NG = MMAX + 1
        grp = np.full((H, Kmax), NG, np.int64)
        for i in range(H):
            Rout[i, :len(self.mics[i])] = self.mics[i]
            grp[i, :len(self.mics[i])] = np.minimum(self.heads[i]["m"], NG)
        CNL = np.array([h["CNL"] for h in self.heads])
        nk = np.array([len(h["j"]) for h in self.heads])
        if self.port:
            pS = self.port["S"]; pM = RHO * pS * self.port["L"]
            wH = C * np.sqrt(pS / (self.V * self.port["L"]))
            pR = pM * wH / self.port["Q"]; pOut = RHO * pS / (2 * np.pi * self.port.get("mic_R", 0.4))
        else:
            pS, pM, pR, pOut = 0.0, 1.0, 0.0, 0.0
        ptr, ch, ck, cc = self.cc
        if self.cm is not None:
            cw2 = (4 / dt ** 2) * np.sin(self.cm["w"] * dt / 2) ** 2
            cdamp = np.exp(-2 * self.cm["sig"] * dt); csrc = RHO * C * C / self.cm["Lam"]
        else:
            cw2 = np.zeros(0); cdamp = np.zeros(0); csrc = np.zeros(0)
        ev = sorted(self.events, key=lambda e: e["t"])
        E = max(len(ev), 1)
        NCM = max([e["W"].shape[0] for e in ev] + [1]); NBM = max([len(e["st"]["Mg"]) for e in ev] + [1])
        W = np.zeros((E, NCM, Kmax)); S = np.ones((E, NCM, NBM)); Mg = np.ones((E, NBM)); Kg = np.zeros((E, NBM))
        Dg = np.zeros((E, NBM)); gv0 = np.zeros((E, NBM)); g0 = np.zeros((E, NCM)); rig = np.zeros((E, NCM), np.bool_)
        for i, e in enumerate(ev):
            st = e["st"]; nc_, nb_ = st["S"].shape
            W[i, :nc_, :e["W"].shape[1]] = e["W"]; S[i, :nc_, :nb_] = st["S"]; Mg[i, :nb_] = st["Mg"]; Kg[i, :nb_] = st["Kg"]
            Dg[i, :nb_] = st["Dg"]; gv0[i, :nb_] = st["gv0"]; g0[i, :nc_] = st["g0"]; rig[i, :nc_] = st["rigid"]
        arr = lambda f, tp=float: np.array([f(e) for e in ev] if ev else [0], tp)
        n = int(dur / dt)
        out = np.zeros((H * NG + 1, n), np.float32); stats = np.zeros((E, 4)); trace = np.zeros((H, n), np.float32)
        nfs = max([v_[1] for v_ in self.near.values()] + [1])
        Dmax = max([v_[0].shape[0] for v_ in self.near.values()] + [1])
        nD = np.zeros(H, np.int64); nfW = np.zeros((H, Dmax, Kmax if self.near else 1))
        for h_, (W_, _, _) in self.near.items():
            nD[h_] = W_.shape[0]; nfW[h_, :W_.shape[0], :W_.shape[1]] = W_
            Rout[h_, :] = 0.0                                   # the close mic replaces the far one on this head
        nfsum = np.zeros((H, (n // nfs + Dmax + 2) if self.near else 4))
        NE = 2 * (self.ME + 1)
        nke = np.zeros(H, np.int64); k_m = np.zeros((H, Kmax), np.int64); ewc = np.zeros((H, Kmax)); ews = np.zeros((H, Kmax))
        for i, h in enumerate(self.heads):
            if self.ME >= 0:
                sel = h["m"] <= self.ME
                assert sel[:sel.sum()].all()                    # modes are stored by rising m
                nke[i] = sel.sum(); k_m[i, :len(h["m"])] = h["m"]
                A_ = h["T"] * h["kk"] * jv(h["m"] + 1, h["j"])
                cph, sph = np.cos(h["m"] * h["phi"]), np.sin(h["m"] * h["phi"])
                ewc[i, :len(A_)] = np.where(h["ori"] == 0, A_ * cph, -A_ * sph)
                ews[i, :len(A_)] = np.where(h["m"] == 0, 0.0, np.where(h["ori"] == 0, A_ * sph, A_ * cph))
        eout = np.zeros((H * NE, n // self.os + 1)); fout = np.zeros((H, n // self.os + 1)); sout = np.zeros((H, n // self.os + 1))
        rad = np.zeros((E, NBM))
        for i, e in enumerate(ev):
            if "rad" in e["st"]:
                rad[i, :len(e["st"]["rad"])] = e["st"]["rad"]
        _run(n, dt, nk, Om2, edamp, Minv, wNL, CNL, avol, self.shead, Rout, grp, NG, self.cav, pS, pM, pR, pOut,
             self.prad[0], self.prad[1], self.prad[2],
             ptr, ch, ck, cc, cw2, cdamp, csrc, self.rd[0], self.rd[1], self.rd[2],
             arr(lambda e: int(e["t"] / dt), np.int64) if ev else np.array([n + 1], np.int64), arr(lambda e: e["head"], np.int64),
             arr(lambda e: e["dir"]), arr(lambda e: e["W"].shape[0], np.int64), arr(lambda e: len(e["st"]["Mg"]), np.int64),
             W, S, Mg, Kg, Dg, gv0, g0, rig, arr(lambda e: e["st"]["K"]), arr(lambda e: e["st"]["al"]), arr(lambda e: e["st"]["lam"]),
             arr(lambda e: e["st"]["hold"]), arr(lambda e: int(e["st"]["hold_s"] / dt), np.int64), out, stats, trace,
             nD, nfs, nfW, nfsum, self.os, nke, k_m, ewc, ews, eout, fout,
             arr(lambda e: e["st"].get("rough", 0.0)), arr(lambda e: min(2 * np.pi * e["st"].get("rough_hz", 6000.0) * dt, 1.0)),
             rad, arr(lambda e: int(e["st"].get("ring_s", 0.0) / dt), np.int64), sout,
             np.asarray(self.cm["out"], float) if self.cm is not None and "out" in self.cm else np.zeros(len(cw2)),
             arr(lambda e: int(e["st"].get("hold_ramp_s", 0.0) / dt), np.int64))
        from scipy.signal import resample_poly
        n48 = -(-n // self.os)
        w = 2 * np.pi * np.fft.rfftfreq(n48, 1 / self.fs)
        y = np.zeros((H + 1, n48))
        if getattr(self, "keep_orders", False):
            # dajre room feed, off unless set: the far mic's channel per angular order m before the polar
            # angle filter, so the same solve can be heard from another direction (dajre2.room_feed)
            self.order_ch = np.zeros((H, NG, n48))
        for h in range(H):
            x = self.heads[h]["a"] * np.sin(self.mic_th[h]) / C
            for m in range(NG):
                ch_ = resample_poly(out[h * NG + m].astype(np.float64), 1, self.os)
                if getattr(self, "keep_orders", False):
                    self.order_ch[h, m] = ch_[:n48]
                y[h] += ch_[:n48] if h in getattr(self, "close", ()) else np.fft.irfft(np.fft.rfft(ch_) * (1j) ** m * jv(m, w * x), n48)
        y[H] = resample_poly(out[H * NG].astype(np.float64), 1, self.os)
        for h_ in self.near:
            y[h_] += resample_poly(nfsum[h_], 1, self.os // nfs)[:n48]
        self.hoop_force = eout[:, :n48].reshape(H, NE, n48) if NE else None      # N/m, [head, 2m (+1 = sin part), time]
        self.contact_force = fout[:, :n48]                                         # N, per head
        # The stick's own sound, per head it plays on, at 1 m straight in front of that head: a body shaken through
        # the air is a dipole, p = -d/dt(sum of G_i x acceleration_i) / (4 pi c R); G_i from stick().
        self.stick_sound = -np.gradient(sout[:, :n48], axis=1) * self.fs / (4 * np.pi * C)
        self.stats = stats           # per stroke: peak force N, time in contact s, max indentation m, last contact s after start
        self.trace = trace[:, ::self.os]   # tension factor per head
        return y
