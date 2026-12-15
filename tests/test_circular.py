"""Uniform circular motion: helical symmetry of the fields and radiated power."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("numba")

from lw import Charge, Trajectory  # noqa: E402
from lw.fast import FastEngine  # noqa: E402

RAMP = 4.0
CASES = [(0.1, 1.0), (0.8, 0.875)]      # (radius, omega): beta = 0.1 (classical) and 0.7


@pytest.fixture(scope="module", params=CASES, ids=["beta0.1", "beta0.7"])
def traj_engine(request):
    R, W = request.param
    tr = Trajectory(x0=(R, 0, 0))
    tr.rest(0.5)
    tr.circular(R, W, 28.0, ramp=RAMP)
    return tr, FastEngine([Charge(-1.0, tr)]), R, W


def test_orbit_is_a_circle_with_the_right_speed(traj_engine):
    tr, _, R, W = traj_engine
    BETA = R * W
    ts = np.linspace(5.0, 28.0, 300)
    X = np.array([tr.state(np.array(t))[0] for t in ts])
    V = np.array([tr.state(np.array(t))[1] for t in ts])
    assert np.abs(np.hypot(X[:, 0], X[:, 1]) - R).max() < 1e-5 * max(R, 0.1)
    assert np.abs(np.linalg.norm(V, axis=1) - BETA).max() < 5e-6      # O(dt²) between steps
    assert np.abs(np.sum(X * V, axis=1)).max() < 1e-5          # velocity tangent to the circle


def test_helical_symmetry(traj_engine):
    """E(R_φ r, t+Δt) = R_φ E(r, t), φ = ωΔt, once the spin-up is no longer felt."""
    _, eng, R, W = traj_engine
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-8, 8, (150, 2)), np.zeros(150)]
    t0, dt = 22.0, 1.9
    ph = W * dt
    Rm = np.array([[np.cos(ph), -np.sin(ph), 0], [np.sin(ph), np.cos(ph), 0], [0, 0, 1]])
    E0, B0 = eng.fields(P, t0)
    E1, B1 = eng.fields(P @ Rm.T, t0 + dt)
    ok = np.hypot(P[:, 0], P[:, 1]) < t0 - RAMP - 1.0
    assert np.abs(E1 - E0 @ Rm.T)[ok].max() < 1e-4 * np.abs(E0[ok]).max()
    assert np.abs(B1[:, 2] - B0[:, 2])[ok].max() < 1e-4 * np.abs(B0[ok, 2]).max()


def test_radiated_power_equals_relativistic_larmor(traj_engine):
    """Poynting flux through a sphere = (2/3) q² γ⁴ a², a = βω ⟂ v (q²/4πε0 = 1 units)."""
    _, eng, R, W = traj_engine
    BETA = R * W
    GAMMA = 1 / np.sqrt(1 - BETA ** 2)
    n = 160
    u = (np.arange(n) + 0.5) / n
    th = np.arccos(1 - 2 * u)
    ph = 2 * np.pi * (np.arange(2 * n) + 0.5) / (2 * n)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    N = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)
    Rs = 8.0
    E, B = eng.fields(Rs * N, 24.0)
    flux = 4 * np.pi * Rs ** 2 * np.mean(np.sum(np.cross(E, B) * N, -1)) / (4 * np.pi)
    larmor = (2 / 3) * GAMMA ** 4 * (BETA * W) ** 2
    assert abs(flux / larmor - 1) < 5e-3


def _peaks(R, W, Rs=10.0):
    tr = Trajectory(x0=(R, 0, 0)); tr.rest(0.5); tr.circular(R, W, 40.0, ramp=RAMP)
    eng = FastEngine([Charge(-1.0, tr)])
    ts = np.arange(25.0, 25.0 + 2 * np.pi / W, 0.05)
    out = []
    for psi in np.radians([0, 90, 200]):
        P = np.array([[Rs * np.cos(psi), Rs * np.sin(psi), 0.0]])
        out.append(max(abs(eng.fields(P, t)[1][0, 2]) for t in ts) / (R * W * W / Rs))
    return np.array(out)


def test_classical_in_plane_amplitude_is_isotropic_and_tends_to_a_over_R():
    """In the orbit plane |B_z| peaks at the same value in every direction (no beaming);
    that value is a/R (a = beta w) up to an O(beta) Doppler correction (~ 1 + 2.3 beta)."""
    p1 = _peaks(0.1, 1.0)                                   # beta = 0.1
    assert np.ptp(p1) < 0.01 * p1.mean()
    p2 = _peaks(0.02, 1.0)                                  # beta = 0.02
    assert np.ptp(p2) < 0.01 * p2.mean()
    assert abs(p2.mean() - 1) < 0.07 and abs(p1.mean() - 1) < 0.3
    assert abs(p2.mean() - 1) < 0.5 * abs(p1.mean() - 1)    # it tends to 1 as beta -> 0
