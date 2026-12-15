"""Numba backend: same physics as fields.py, compiled and per-point.

Why it is faster than the NumPy version
---------------------------------------
* The retarded-time solve runs per point and stops as soon as *that* point
  has converged (NumPy iterates every point until the slowest one converges).
* No temporary arrays: everything is scalar arithmetic in compiled code.
* Static regions (before the first light shell arrives, or after the last
  one) converge in 1-2 iterations, so they cost almost nothing.

The kernels are serial on purpose: render.py parallelises over frames with
processes, which scales better and avoids oversubscribing the cores.

Field lines can also be traced here with the exact field evaluated at every
RK4 stage (no grid interpolation), which removes the frame-to-frame jitter
that grid interpolation causes near the charge.

Requires numba (pip install numba).
"""
import math

import numpy as np
from numba import njit

_EPS = 1e-10


# ----------------------------------------------------------------------
# Packing of the charges into flat arrays (numba-friendly)
# ----------------------------------------------------------------------
class Pack:
    """All charges concatenated: segment tables plus per-charge constants."""

    def __init__(self, charges):
        tl, tr, X, U, A, off = [], [], [], [], [], [0]
        for c in charges:
            T = c.traj
            tl.append(T._tlook); tr.append(T._tref)
            X.append(T._X); U.append(T._U); A.append(T._A)
            off.append(off[-1] + len(T._tlook))
        self.tlook = np.ascontiguousarray(np.concatenate(tl), float)
        self.tref = np.ascontiguousarray(np.concatenate(tr), float)
        self.X = np.ascontiguousarray(np.concatenate(X), float)
        self.U = np.ascontiguousarray(np.concatenate(U), float)
        self.A = np.ascontiguousarray(np.concatenate(A), float)
        self.off = np.array(off, np.int64)
        self.xinit = np.array([c.traj._x_init for c in charges], float)
        self.binit = np.array([c.traj.beta_initial for c in charges], float)
        self.q = np.array([c.q for c in charges], float)

    def args(self):
        return (self.tlook, self.tref, self.X, self.U, self.A,
                self.off, self.xinit, self.binit, self.q)


# ----------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------
@njit(cache=True)
def _state(t, tlook, tref, X, U, A, o0, o1, k):
    """(x, beta, bdot) of charge k at time t. Segment tables are [o0:o1]."""
    i = np.searchsorted(tlook[o0:o1], t, side="right") - 1
    j = o0 + i
    dt = t - tref[j]
    x0, x1, x2 = X[j, 0], X[j, 1], X[j, 2]
    u0, u1, u2 = U[j, 0], U[j, 1], U[j, 2]
    a0, a1, a2 = A[j, 0], A[j, 1], A[j, 2]
    ux, uy, uz = u0 + a0 * dt, u1 + a1 * dt, u2 + a2 * dt
    Am = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
    if Am > _EPS:
        h0, h1, h2 = a0 / Am, a1 / Am, a2 / Am
        u0p = u0 * h0 + u1 * h1 + u2 * h2
        t0, t1, t2 = u0 - u0p * h0, u1 - u0p * h1, u2 - u0p * h2
        s = 1.0 + t0 * t0 + t1 * t1 + t2 * t2
        rs = math.sqrt(s)
        upar = u0p + Am * dt
        g = math.sqrt(s + upar * upar)
        g0 = math.sqrt(s + u0p * u0p)
        par = dt * (upar + u0p) / (g + g0)
        perp = (math.asinh(upar / rs) - math.asinh(u0p / rs)) / Am
        px = x0 + h0 * par + t0 * perp
        py = x1 + h1 * par + t1 * perp
        pz = x2 + h2 * par + t2 * perp
    else:
        gi = math.sqrt(1.0 + u0 * u0 + u1 * u1 + u2 * u2)
        px, py, pz = x0 + u0 / gi * dt, x1 + u1 / gi * dt, x2 + u2 / gi * dt
    g = math.sqrt(1.0 + ux * ux + uy * uy + uz * uz)
    bx, by, bz = ux / g, uy / g, uz / g
    ua = ux * a0 + uy * a1 + uz * a2
    g3 = g * g * g
    return (px, py, pz, bx, by, bz,
            a0 / g - ux * ua / g3, a1 / g - uy * ua / g3, a2 / g - uz * ua / g3)


@njit(cache=True)
def _retarded(rx, ry, rz, t, tlook, tref, X, U, A, o0, o1, k, xinit, binit):
    dx, dy, dz = rx - xinit[k, 0], ry - xinit[k, 1], rz - xinit[k, 2]
    a = t - math.sqrt(dx * dx + dy * dy + dz * dz)
    lo = (a / (1.0 - binit[k]) if a < 0 else a / 2.0) - 1e-9
    hi = t
    s = _state(hi, tlook, tref, X, U, A, o0, o1, k)
    tau = t - math.sqrt((rx - s[0]) ** 2 + (ry - s[1]) ** 2 + (rz - s[2]) ** 2)
    tau = min(max(tau, lo), hi)
    for _ in range(80):
        s = _state(tau, tlook, tref, X, U, A, o0, o1, k)
        vx, vy, vz = rx - s[0], ry - s[1], rz - s[2]
        R = max(math.sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
        g = t - tau - R
        if g > 0:
            lo = tau
        else:
            hi = tau
        kappa = 1.0 - (vx * s[3] + vy * s[4] + vz * s[5]) / R
        new = tau + g / kappa
        if not (new > lo and new < hi):
            new = 0.5 * (lo + hi)
        done = abs(new - tau) < 1e-12
        tau = new
        if done:
            break
    return tau


@njit(cache=True)
def _field_point(rx, ry, rz, t, tlook, tref, X, U, A, off, xinit, binit, q):
    """Total (E, B) at one point: superposition over all charges."""
    Ex = Ey = Ez = Bx = By = Bz = 0.0
    for k in range(len(q)):
        o0, o1 = off[k], off[k + 1]
        tau = _retarded(rx, ry, rz, t, tlook, tref, X, U, A, o0, o1, k, xinit, binit)
        s = _state(tau, tlook, tref, X, U, A, o0, o1, k)
        vx, vy, vz = rx - s[0], ry - s[1], rz - s[2]
        R = max(math.sqrt(vx * vx + vy * vy + vz * vz), 1e-12)
        nx, ny, nz = vx / R, vy / R, vz / R
        bx, by, bz = s[3], s[4], s[5]
        kappa = 1.0 - (nx * bx + ny * by + nz * bz)
        bb = bx * bx + by * by + bz * bz
        k3 = kappa ** 3
        cv = (1.0 - bb) / (k3 * R * R)
        mx, my, mz = nx - bx, ny - by, nz - bz
        # c = (n - β) × β̇ ;  acc = n × c / (κ³ R)
        cx = my * s[8] - mz * s[7]
        cy = mz * s[6] - mx * s[8]
        cz = mx * s[7] - my * s[6]
        ca = 1.0 / (k3 * R)
        ex = q[k] * (mx * cv + (ny * cz - nz * cy) * ca)
        ey = q[k] * (my * cv + (nz * cx - nx * cz) * ca)
        ez = q[k] * (mz * cv + (nx * cy - ny * cx) * ca)
        Ex += ex; Ey += ey; Ez += ez
        Bx += ny * ez - nz * ey
        By += nz * ex - nx * ez
        Bz += nx * ey - ny * ex
    return Ex, Ey, Ez, Bx, By, Bz


@njit(cache=True)
def _grid_kernel(P, t, tlook, tref, X, U, A, off, xinit, binit, q, out):
    for i in range(P.shape[0]):
        r = _field_point(P[i, 0], P[i, 1], P[i, 2], t,
                         tlook, tref, X, U, A, off, xinit, binit, q)
        for c in range(6):
            out[i, c] = r[c]


@njit(cache=True)
def _direction(px, py, sign, t, tlook, tref, X, U, A, off, xinit, binit, q):
    r = _field_point(px, py, 0.0, t, tlook, tref, X, U, A, off, xinit, binit, q)
    m = math.hypot(r[0], r[1]) + 1e-30
    return sign * r[0] / m, sign * r[1] / m


@njit(cache=True)
def _near_charge(px, py, t, d2, tlook, tref, X, U, A, off):
    """True if (px, py) is within sqrt(d2) of any charge at time t (line ends there)."""
    for k in range(len(off) - 1):
        s = _state(t, tlook, tref, X, U, A, off[k], off[k + 1], k)
        if (px - s[0]) ** 2 + (py - s[1]) ** 2 < d2:
            return True
    return False


@njit(cache=True)
def _trace_kernel(cx, cy, n, r0, h, steps, x0, x1, y0, y1, t,
                  tlook, tref, X, U, A, off, xinit, binit, q, path):
    """RK4 field lines of E from a ring of seeds; exact field at every stage.

    path: (n, steps+1, 2), filled with NaN after a line ends: it leaves the
    window or reaches another charge (a line ends on a charge of opposite sign).
    """
    path[:] = np.nan
    stop2 = (0.35 * r0) ** 2
    for i in range(n):
        ang = 2.0 * math.pi * (i + 0.5) / n
        rxh, ryh = math.cos(ang), math.sin(ang)
        px, py = cx + r0 * rxh, cy + r0 * ryh
        e = _field_point(px, py, 0.0, t, tlook, tref, X, U, A, off, xinit, binit, q)
        sign = 1.0 if (e[0] * rxh + e[1] * ryh) >= 0 else -1.0
        path[i, 0, 0] = px
        path[i, 0, 1] = py
        for s in range(steps):
            k1x, k1y = _direction(px, py, sign, t, tlook, tref, X, U, A, off, xinit, binit, q)
            k2x, k2y = _direction(px + 0.5 * h * k1x, py + 0.5 * h * k1y, sign, t,
                                  tlook, tref, X, U, A, off, xinit, binit, q)
            k3x, k3y = _direction(px + 0.5 * h * k2x, py + 0.5 * h * k2y, sign, t,
                                  tlook, tref, X, U, A, off, xinit, binit, q)
            k4x, k4y = _direction(px + h * k3x, py + h * k3y, sign, t,
                                  tlook, tref, X, U, A, off, xinit, binit, q)
            px += h / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
            py += h / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
            if px < x0 or px > x1 or py < y0 or py > y1:
                break
            if _near_charge(px, py, t, stop2, tlook, tref, X, U, A, off):
                path[i, s + 1, 0] = px
                path[i, s + 1, 1] = py
                break
            path[i, s + 1, 0] = px
            path[i, s + 1, 1] = py


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
class FastEngine:
    """Numba field engine for a list of charges (build once, reuse every frame)."""

    def __init__(self, charges):
        self.charges = list(charges)
        self.pack = Pack(self.charges)

    def fields(self, r, t):
        """(E, B) at points r (..., 3); same convention as lw.total_field."""
        r = np.asarray(r, float)
        P = np.ascontiguousarray(r.reshape(-1, 3))
        out = np.empty((P.shape[0], 6))
        _grid_kernel(P, float(t), *self.pack.args(), out)
        out = out.reshape(*r.shape[:-1], 6)
        return out[..., :3], out[..., 3:]

    def field_lines(self, t, center, xlim, ylim, n_lines=28, r0=0.45, h=0.04,
                    max_length=42.0):
        """Field lines of E in the z=0 plane, seeded on a ring around `center`."""
        steps = int(round(max_length / h))
        path = np.empty((n_lines, steps + 1, 2))
        _trace_kernel(float(center[0]), float(center[1]), n_lines, r0, h, steps,
                      xlim[0], xlim[1], ylim[0], ylim[1], float(t),
                      *self.pack.args(), path)
        lines = []
        for i in range(n_lines):
            p = path[i]
            p = p[~np.isnan(p[:, 0])]
            if len(p) > 1:
                lines.append(p)
        return lines
