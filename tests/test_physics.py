"""Verification of the physics core against known results.

Run:  python tests/test_physics.py      (or:  pytest tests/)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lw import Charge, Trajectory, charge_field, retarded_time  # noqa: E402


def _log(msg):
    print("OK  ", msg)


def _sphere(radius, n=48):
    """Points, normals and weights of a sphere (Gauss-Legendre in cosθ × uniform φ)."""
    mu, w = np.polynomial.legendre.leggauss(n)
    phi = (np.arange(2 * n) + 0.5) * np.pi / n
    MU, PHI = np.meshgrid(mu, phi, indexing="ij")
    s = np.sqrt(1 - MU ** 2)
    nn = np.stack([s * np.cos(PHI), s * np.sin(PHI), MU], axis=-1)
    W = (w[:, None] * (np.pi / n) * np.ones_like(PHI)) * radius ** 2
    return radius * nn, nn, W


def test_trajectory_vs_numerical_integration():
    tr = Trajectory(x0=(1, -2, 0.5))
    tr.rest(1.0).force((0.4, 0.1, 0), 2.0).coast(1.0)
    tr.force((0, 0.5, 0.2), 1.5).brake(2.0).rest(1.0)
    t = np.linspace(-1, tr.t_end + 1, 40001)
    x, beta, _ = tr.state(t)
    num = np.cumsum((beta[1:] + beta[:-1]) / 2 * np.diff(t)[:, None], axis=0)
    err = np.max(np.abs((x[1:] - x[0]) - num))
    assert err < 1e-7, err
    assert np.max(np.linalg.norm(beta, axis=-1)) < 1
    assert np.linalg.norm(tr.state(tr.t_end + 5)[1]) < 1e-9      # ends at rest
    _log(f"analytic position vs numerical integral of β: error {err:.1e}")


def test_continuity():
    tr = Trajectory()
    tr.rest(1).force((0.5, 0, 0), 2).coast(2).force((0, 0.4, 0), 1).brake(2)
    worst = 0.0
    for seg in tr.segments:
        for t in (seg["t0"], seg["t1"]):
            a = tr.state(t - 1e-9)
            b = tr.state(t + 1e-9)
            worst = max(worst, np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max())
    assert worst < 1e-8, worst
    _log(f"position and velocity continuous across segments (jump {worst:.1e})")


def test_static_coulomb():
    c = Charge(-1.0, Trajectory(x0=(0.5, 0, 0)))
    c.traj.rest(1.0)
    r = np.random.default_rng(1).normal(size=(500, 3)) * 4
    E, B = charge_field(c, r, 7.0)
    Rv = r - np.array([0.5, 0, 0])
    R = np.linalg.norm(Rv, axis=-1, keepdims=True)
    Ec = -Rv / R ** 3
    err = np.max(np.abs(E - Ec) / np.abs(Ec).max())
    assert err < 1e-12 and np.abs(B).max() < 1e-12, err
    _log(f"static charge = Coulomb: relative error {err:.1e}, B = 0")


def test_constant_velocity():
    b = np.array([0.6, 0.3, 0.0])
    tr = Trajectory(x0=(0, 0, 0), beta0=b)
    tr.coast(5)
    c = Charge(1.0, tr)
    t = 3.0
    r = np.random.default_rng(2).normal(size=(500, 3)) * 5
    E, B = charge_field(c, r, t)
    # Exact field of a uniformly moving charge (in terms of the PRESENT position):
    xa = b * t
    Rv = r - xa
    bb = b @ b
    R = np.linalg.norm(Rv, axis=-1)
    sin2 = 1 - (Rv @ b) ** 2 / (bb * R ** 2)
    Eex = (1 - bb) * Rv / ((R ** 3) * (1 - bb * sin2) ** 1.5)[:, None]
    err = np.max(np.abs(E - Eex) / np.abs(Eex).max())
    Bex = np.cross(b, Eex)
    errB = np.max(np.abs(B - Bex) / np.abs(Bex).max())
    assert err < 1e-10 and errB < 1e-10, (err, errB)
    _log(f"constant velocity = Heaviside/Lorentz field: E {err:.1e}, B {errB:.1e}")


def test_retarded_time():
    tr = Trajectory(x0=(0, 0, 0))
    tr.rest(1).force((0.4, 0.1, 0), 3).coast(2).force((0, 0.3, 0), 2).brake(3)
    r = np.random.default_rng(3).normal(size=(4000, 3)) * 12
    worst = 0.0
    for t in (0.5, 4.0, 9.0, 14.0, 25.0):
        tau = retarded_time(tr, r, t)
        x, _, _ = tr.state(tau)
        res = np.abs(t - tau - np.linalg.norm(r - x, axis=-1))
        worst = max(worst, res.max())
    assert worst < 1e-10, worst
    _log(f"retarded-time equation: max residual {worst:.1e}")


def test_gauss_law():
    """The flux of E through a sphere (same instant) containing the charge is 4πq,
    even while the charge accelerates (the radiation part has zero net flux)."""
    q = -1.0
    tr = Trajectory(x0=(0.3, 0, 0))
    tr.rest(1).force((0.5, 0.2, 0), 3).coast(1)
    c = Charge(q, tr)
    pts, nn, W = _sphere(3.0)
    worst = 0.0
    for t in (0.5, 2.5, 4.0, 4.9):
        E, _ = charge_field(c, pts, t)
        flux = np.sum(W * np.sum(E * nn, axis=-1))
        worst = max(worst, abs(flux / (4 * np.pi * q) - 1))
    assert worst < 2e-3, worst
    _log(f"Gauss's law while the charge accelerates: relative error {worst:.1e}")


def test_larmor():
    """Radiated power (Poynting flux through a distant sphere) = (2/3) q² a²."""
    a = 1e-3
    q = 1.0
    tr = Trajectory(x0=(0, 0, 0)).force((a, 0, 0), 4.0)
    c = Charge(q, tr)
    R = 1000.0
    pts, nn, W = _sphere(R, n=40)
    t_obs = R + 2.0          # emitted around t ≈ 2, mid-acceleration
    E, B = charge_field(c, pts, t_obs)
    S = np.cross(E, B) / (4 * np.pi)
    P = np.sum(W * np.sum(S * nn, axis=-1))
    Pl = 2.0 / 3.0 * q ** 2 * a ** 2
    err = abs(P / Pl - 1)
    assert err < 0.02, err
    _log(f"Larmor formula: power {P:.4e} vs {Pl:.4e} (error {err:.1%})")


if __name__ == "__main__":
    tests = [test_trajectory_vs_numerical_integration, test_continuity,
             test_static_coulomb, test_constant_velocity,
             test_retarded_time, test_gauss_law, test_larmor]
    failures = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failures += 1
            print("FAIL", t.__name__, e)
    sys.exit(1 if failures else 0)
