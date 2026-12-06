"""Physically modelled thin metal plate, linear and nonlinear. No samples.

Linear plate (Kirchhoff, simply supported): closed-form modes, used for the plate reverb (an EMT-style sheet
driven at one point and read by two contact pickups).

Nonlinear plate (von Karman): bending coupled to in-plane stretch through an Airy stress function F,
    rho h w_tt = -D lap^2 w + L(w, F) - loss + drive,        lap^2 F = -(E h / 2) L(w, w)
solved in the plate's own sine modes with the products taken on a 3/2-oversampled grid, so the cubic term
is alias-free and the scheme has a conserved energy to check against. This is what makes a struck sheet
start dark and bloom upward, and glide in pitch, instead of ringing like a bell.
Edge condition on F is the simplified one (F = lap F = 0): it keeps the stress solve diagonal.
"""
import numpy as np


class Plate:
    def __init__(self, Lx, Ly, h, fmax, t60_lo, t60_hi, E=2.0e11, rho=7860.0, nu=0.3, fs=48000, os=2):
        self.Lx, self.Ly, self.h, self.E, self.rho = Lx, Ly, h, E, rho
        self.D = E * h ** 3 / (12 * (1 - nu ** 2))
        self.kappa = np.sqrt(self.D / (rho * h))
        self.fs, self.os = fs, os
        self.dt = 1 / (fs * os)
        Nx = int(Lx * np.sqrt(2 * fmax / (np.pi * self.kappa)))
        Ny = int(Ly * np.sqrt(2 * fmax / (np.pi * self.kappa)))
        self.Nx, self.Ny = Nx, Ny
        m = np.arange(1, Nx + 1); n = np.arange(1, Ny + 1)
        self.kx = m * np.pi / Lx; self.ky = n * np.pi / Ly
        self.k2 = self.kx[:, None] ** 2 + self.ky[None, :] ** 2
        self.w = self.kappa * self.k2
        self.f = self.w / (2 * np.pi)
        self.mask = self.f < fmax
        s_lo, s_hi = 6.91 / t60_lo, 6.91 / t60_hi
        self.sig = s_lo + (s_hi - s_lo) * self.f / fmax
        Px = int(np.ceil(1.5 * Nx)) + 1; Py = int(np.ceil(1.5 * Ny)) + 1
        x = np.arange(1, Px + 1) * Lx / (Px + 1); y = np.arange(1, Py + 1) * Ly / (Py + 1)
        self.Sx = np.sin(np.outer(x, self.kx)); self.Cx = np.cos(np.outer(x, self.kx))
        self.Sy = np.sin(np.outer(y, self.ky)); self.Cy = np.cos(np.outer(y, self.ky))
        self.SxT = self.Sx.T * (2 / (Px + 1)); self.SyA = self.Sy * (2 / (Py + 1))
        self.kxky = np.outer(self.kx, self.ky)
        self.nmodes = int(self.mask.sum())

    def phi(self, x, y):
        return np.outer(np.sin(self.kx * x * self.Lx), np.sin(self.ky * y * self.Ly))

    def _nl(self, W):
        """modal force from stretch, per unit rho h; also returns the stress coefficients."""
        Sx, Sy, Cx, Cy = self.Sx, self.Sy, self.Cx, self.Cy
        wxx = Sx @ (-(self.kx[:, None] ** 2) * W) @ Sy.T
        wyy = Sx @ (-(self.ky[None, :] ** 2) * W) @ Sy.T
        wxy = Cx @ (self.kxky * W) @ Cy.T
        Fh = -(self.E * self.h / 2) * (self.SxT @ (2 * (wxx * wyy - wxy * wxy)) @ self.SyA) / self.k2 ** 2
        Fxx = Sx @ (-(self.kx[:, None] ** 2) * Fh) @ Sy.T
        Fyy = Sx @ (-(self.ky[None, :] ** 2) * Fh) @ Sy.T
        Fxy = Cx @ (self.kxky * Fh) @ Cy.T
        nl = self.SxT @ (wxx * Fyy + wyy * Fxx - 2 * wxy * Fxy) @ self.SyA
        return nl / (self.rho * self.h), Fh

    def energy(self, W, Wprev, Fh):
        A4 = self.Lx * self.Ly / 4
        V = (W - Wprev) / self.dt
        Wm = 0.5 * (W + Wprev)
        return (0.5 * self.rho * self.h * A4 * np.sum(V ** 2 + self.w ** 2 * Wm ** 2)
                + A4 * np.sum(self.k2 ** 2 * Fh ** 2) / (2 * self.E * self.h))

    def render(self, dur, strikes=(), drive=None, drive_pos=(0.31, 0.37), pickups=((0.23, 0.71), (0.79, 0.58)),
               lossless=False, linear=False, energy_every=0):
        """strikes: (t, x, y, peak_force_N, width_s) raised-cosine pushes. drive: audio at fs as a force in N.
        Returns stereo pickup velocity at fs, and diagnostics."""
        dt = self.dt
        n = int(dur / dt)
        sig = np.zeros_like(self.sig) if lossless else self.sig
        c1 = 2 * np.exp(-sig * dt) * np.cos(np.sqrt(np.maximum(self.w ** 2 - sig ** 2, 0)) * dt) * self.mask
        c2 = np.exp(-2 * sig * dt) * self.mask
        c3 = dt * dt * self.mask
        mm = 4 / (self.rho * self.h * self.Lx * self.Ly)
        force = np.zeros(n)
        shapes = []
        for (t, x, y, Fp, wdt) in strikes:
            i0 = int(t / dt); L = int(wdt / dt)
            pulse = 0.5 * Fp * (1 - np.cos(2 * np.pi * np.arange(L) / L))
            shapes.append((i0, L, pulse, self.phi(x, y) * mm))
        if drive is not None:
            from scipy.signal import resample_poly
            d = resample_poly(drive, self.os, 1)[:n]
            dphi = self.phi(*drive_pos) * mm
        P = [self.phi(*p) for p in pickups]
        W = np.zeros((self.Nx, self.Ny)); Wp = W.copy()
        out = np.zeros((2, n)); wmax = 0.0; en = []
        for i in range(n):
            if linear:
                acc = 0.0; Fh = 0.0
            else:
                acc, Fh = self._nl(W)
            for (i0, L, pulse, ph) in shapes:
                if i0 <= i < i0 + L:
                    acc = acc + pulse[i - i0] * ph
            if drive is not None and i < len(d):
                acc = acc + d[i] * dphi
            Wn = c1 * W - c2 * Wp + c3 * acc
            out[0, i] = np.sum(P[0] * (Wn - Wp)); out[1, i] = np.sum(P[1] * (Wn - Wp))
            if energy_every and i % energy_every == 0:
                en.append(self.energy(W, Wp, Fh if not linear else np.zeros_like(W)))
                wmax = max(wmax, float(np.abs(self.Sx @ W @ self.Sy.T).max()))
            Wp, W = W, Wn
            if not np.isfinite(W[0, 0]):
                raise FloatingPointError(f"plate blew up at {i * dt:.4f} s")
        from scipy.signal import resample_poly
        y = resample_poly(out / (2 * dt), 1, self.os, axis=1)
        return y, dict(energy=np.array(en), wmax=wmax)

    def impulse(self, dur, src=(0.31, 0.37), pickups=((0.23, 0.71), (0.79, 0.58))):
        """Linear impulse response (velocity at the pickups per unit impulse), closed form."""
        t = np.arange(int(dur * self.fs)) / self.fs
        w = self.w[self.mask]; s = self.sig[self.mask]
        a = self.phi(*src)[self.mask]
        out = np.zeros((2, len(t)))
        for c, p in enumerate(pickups):
            g = a * self.phi(*p)[self.mask]
            for i0 in range(0, len(w), 256):
                sl = slice(i0, i0 + 256)
                out[c] += (g[sl, None] * np.exp(-s[sl, None] * t) * np.cos(w[sl, None] * t)).sum(0)
        return out
