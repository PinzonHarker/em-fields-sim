"""Seeding of electric field lines with equal flux per line.

A drawn field line stands for a fixed amount of electric flux. For a charge at rest the
lines are spaced uniformly in angle. If the charge moves, the same lines (same flux each)
are no longer uniform in angle around the *present* position: for uniform motion they
crowd towards the plane perpendicular to the velocity (Lorentz contraction of the field,
see e.g. Hecht, Optics, Fig. 3.26). Seeding every frame at uniform angles breaks this:
the outer, still undisturbed part of the field (which belongs to the charge as it was
before it moved) would then change from frame to frame.

Construction (field symmetric about the x axis, i.e. motion along x). On a small sphere
of radius r0 around the charge the flux through the cap of polar angle theta is

    F(theta) = 2 pi r0^2 * integral_0^theta  E.r_hat  sin(theta') d theta'

(normalised by its value at theta = pi, the total flux 4 pi q by Gauss's law). A line with
"rest label" vartheta (uniform in angle for a charge at rest, where F = (1-cos vartheta)/2)
starts at the polar angle theta with  F(theta) = (1 - cos vartheta)/2.
"""
import numpy as np


def is_axial(charges, duration, tol=1e-9):
    """True if every charge moves along a line parallel to the x axis."""
    t = np.linspace(0.0, duration, 400)
    for ch in charges:
        x = np.array([ch.traj.state(np.array(tt))[0] for tt in t])
        if np.ptp(x[:, 1]) > tol or np.ptp(x[:, 2]) > tol:
            return False
    ys = {round(float(ch.traj.state(np.array(0.0))[0][1]), 9) for ch in charges}
    zs = {round(float(ch.traj.state(np.array(0.0))[0][2]), 9) for ch in charges}
    return len(ys) == 1 and len(zs) == 1


def uniform_angles(n):
    return 2.0 * np.pi * (np.arange(n) + 0.5) / n


def flux_seed_angles(E_fn, center, r0, n, samples=1441):
    """Seed angles (n,) on the ring of radius r0 so that each line carries equal flux.

    E_fn(points (m, 2)) -> E (m, 2) in the plane. Falls back to uniform angles if the
    flux through the ring is not usable.
    """
    th = np.linspace(0.0, np.pi, samples)
    rh = np.stack([np.cos(th), np.sin(th)], axis=-1)
    E = np.asarray(E_fn(np.asarray(center)[None, :2] + r0 * rh), float)
    g = np.sum(E * rh, axis=-1) * np.sin(th)
    F = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(th))])
    if not np.isfinite(F[-1]) or abs(F[-1]) < 1e-12:
        return uniform_angles(n)
    f = np.maximum.accumulate(F / F[-1])                 # monotone, 0 -> 1
    f = f + 1e-12 * np.arange(samples)                   # strictly increasing for interp
    f = (f - f[0]) / (f[-1] - f[0])
    lab = uniform_angles(n)
    upper = lab <= np.pi
    vt = np.where(upper, lab, 2.0 * np.pi - lab)         # label of the mirrored half
    theta = np.interp(0.5 * (1.0 - np.cos(vt)), f, th)
    return np.where(upper, theta, -theta)
