"""Magnetic field lines: closed loops, div B = 0 (numba backend)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("numba")

from lw import Charge, Trajectory  # noqa: E402
from lw.fast import FastEngine  # noqa: E402

W, AMP = 2 * np.pi / 3, 0.05           # same as scenarios/electron_antenna.py


def antenna(axis):
    d = np.asarray(axis, float) / np.linalg.norm(axis)
    tr = Trajectory(x0=tuple(AMP * d))
    tr.rest(0.5)
    tr.restoring(k=W ** 2, center=(0, 0, 0), duration=8 * 3.0)
    return FastEngine([Charge(-1.0, tr)]), d


@pytest.mark.parametrize("axis", [(1, 0, 0), (1, 1, 1)])
def test_b_lines_close_around_dipole_axis(axis):
    eng, d = antenna(axis)
    rng = np.random.default_rng(0)
    seeds = []
    for _ in range(8):
        v = rng.normal(size=3); v -= v.dot(d) * d; v /= np.linalg.norm(v)
        seeds.append(rng.uniform(-5, 5) * d + rng.uniform(1.0, 7.0) * v)
    seeds = np.array(seeds)
    lines, info = eng.trace3d(seeds, 20.0, "B", h=0.04, max_length=60.0)
    assert np.all(info[:, 0] == 1), "every B line must close"
    assert info[:, 1].max() < 1e-6                       # closure error
    for s, line in zip(seeds, lines):
        along = (line - s) @ d                           # stays in the plane ⟂ axis
        rho = np.linalg.norm(line - np.outer(line @ d, d), axis=1)
        assert np.abs(along).max() < 1e-9
        assert np.abs(rho - rho[0]).max() < 1e-6         # circle around the axis


def test_div_b_zero_flux_through_spheres():
    eng, _ = antenna((1, 0, 0))
    n = 160
    u = (np.arange(n) + 0.5) / n
    th = np.arccos(1 - 2 * u)                            # equal-area grid on the sphere
    ph = 2 * np.pi * (np.arange(2 * n) + 0.5) / (2 * n)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    nrm = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)
    for c, r in [((0, 0, 0), 2.0), ((3.0, 1.0, -0.5), 1.5), ((0, 4.0, 0), 2.5)]:
        _, B = eng.fields(np.asarray(c) + r * nrm, 20.0)
        flux = np.mean(np.sum(B * nrm, -1))              # ∮ B·n dA / (4π r²)
        scale = np.mean(np.abs(np.sum(B * nrm, -1)))
        assert abs(flux) < 5e-3 * scale             # quadrature error of the grid
