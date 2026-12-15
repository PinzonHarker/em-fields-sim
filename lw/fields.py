"""Liénard–Wiechert fields of point charges on arbitrary trajectories.

Units: c = 1 and q/(4πε₀) = 1 (charge is given in those units; an electron
is q = -1). With this:

    E = q [ (n-β)(1-β²) / (κ³R²)  +  n×((n-β)×β̇) / (κ³R) ]_ret
    B = n × E                                   (with c = 1)

where n = (r - x_ret)/R, κ = 1 - n·β, and everything is evaluated at the
retarded time t_r defined by  t_r + |r - x(t_r)| = t.

The fields of several charges add up (superposition). The functions work on
arrays of points (..., 3), so going from 2D to 3D only requires passing a
3D grid.
"""
import numpy as np

from .trajectory import Trajectory


class Charge:
    def __init__(self, q, trajectory: Trajectory):
        self.q = float(q)
        self.traj = trajectory


def retarded_time(traj, r, t, max_iter=80, tol=1e-12):
    """Solve t_r + |r - x(t_r)| = t for every point r (..., 3).

    g(τ) = t - τ - |r - x(τ)| is strictly decreasing (|β| < 1), so the
    root is unique. Newton's method guarded by a bisection bracket is used:
    robust and, in practice, converges in a few iterations.
    """
    r = np.asarray(r, float)
    shape = r.shape[:-1]
    D = np.linalg.norm(r - traj._x_init, axis=-1)
    a = t - D
    # safe lower bound for t_r (uses |β| < 1 and the initial velocity)
    lo = np.where(a < 0, a / (1.0 - traj.beta_initial), a / 2.0) - 1e-9
    hi = np.full(shape, float(t))
    x_t, _, _ = traj.state(hi)
    tau = np.clip(t - np.linalg.norm(r - x_t, axis=-1), lo, hi)

    for _ in range(max_iter):
        x, beta, _ = traj.state(tau)
        Rv = r - x
        R = np.maximum(np.linalg.norm(Rv, axis=-1), 1e-12)
        g = t - tau - R
        positive = g > 0
        lo = np.where(positive, tau, lo)
        hi = np.where(positive, hi, tau)
        kappa = 1.0 - np.sum(Rv * beta, axis=-1) / R
        new = tau + g / kappa
        outside = ~((new > lo) & (new < hi))
        new = np.where(outside, 0.5 * (lo + hi), new)
        done = np.max(np.abs(new - tau)) < tol
        tau = new
        if done:
            break
    return tau


def charge_field(charge, r, t):
    """(E, B) of one charge at points r (..., 3) at time t."""
    r = np.asarray(r, float)
    tau = retarded_time(charge.traj, r, t)
    x, beta, bdot = charge.traj.state(tau)
    Rv = r - x
    R = np.maximum(np.linalg.norm(Rv, axis=-1), 1e-12)
    n = Rv / R[..., None]
    kappa = 1.0 - np.sum(n * beta, axis=-1)
    bb = np.sum(beta * beta, axis=-1)
    k3 = kappa ** 3
    E_vel = (n - beta) * ((1.0 - bb) / (k3 * R ** 2))[..., None]
    E_acc = np.cross(n, np.cross(n - beta, bdot)) / (k3 * R)[..., None]
    E = charge.q * (E_vel + E_acc)
    B = np.cross(n, E)
    return E, B


def total_field(charges, r, t):
    """Superposition of the fields of all charges."""
    E = 0.0
    B = 0.0
    for c in charges:
        e, b = charge_field(c, r, t)
        E = E + e
        B = B + b
    return E, B
