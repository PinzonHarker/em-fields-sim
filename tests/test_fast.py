"""The numba backend must reproduce the NumPy fields and field lines."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lw import Charge, Trajectory, total_field  # noqa: E402

try:
    from lw.fast import FastEngine  # noqa: E402
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


def _charges():
    a = Trajectory(x0=(-3.0, 0.0, 0.0))
    a.rest(0.5).force((0.4, 0.2, 0.0), 6.0).brake(4.0).rest(2.0)
    b = Trajectory(x0=(2.0, 1.0, 0.0), beta0=(0.0, -0.5, 0.0))
    b.coast(3.0).force((0.0, 0.5, 0.0), 5.0)
    return [Charge(-1.0, a), Charge(1.0, b)]


def test_numba_matches_numpy():
    if not HAVE_NUMBA:
        print("numba not installed: skipped")
        return
    ch = _charges()
    eng = FastEngine(ch)
    rng = np.random.default_rng(0)
    P = np.concatenate([rng.uniform(-8, 8, (4000, 2)), np.zeros((4000, 1))], axis=1)
    worst = 0.0
    for t in (0.2, 0.5, 3.0, 7.0, 11.0, 12.5, 15.0, 20.0):
        En, Bn = total_field(ch, P, t)
        Ef, Bf = eng.fields(P, t)
        scale = np.maximum(np.linalg.norm(En, axis=-1), 1e-6)
        rel = np.max(np.abs(En - Ef).max(axis=-1) / scale)
        worst = max(worst, rel, np.max(np.abs(Bn - Bf)) / max(np.abs(Bn).max(), 1e-6))
    print(f"numba vs numpy fields: worst relative difference {worst:.1e}")
    assert worst < 1e-8


def test_numba_lines_are_lines_of_E():
    if not HAVE_NUMBA:
        return
    ch = _charges()
    eng = FastEngine(ch)
    t = 5.0
    c = ch[0].traj.state(np.array(t))[0][:2]
    lines = eng.field_lines(t, c, (-12, 12), (-8, 8))
    assert len(lines) > 10
    # tangent of every line must be parallel to E at (almost) every vertex
    worst = 0.0
    for L in lines:
        mid = 0.5 * (L[1:] + L[:-1])
        tang = np.diff(L, axis=0)
        tang /= np.linalg.norm(tang, axis=1)[:, None]
        P = np.concatenate([mid, np.zeros((len(mid), 1))], axis=1)
        E, _ = total_field(ch, P, t)
        e = E[:, :2] / np.linalg.norm(E[:, :2], axis=1)[:, None]
        cross = np.abs(tang[:, 0] * e[:, 1] - tang[:, 1] * e[:, 0])
        worst = max(worst, np.median(cross))
    print(f"numba lines: median |sin(angle between tangent and E)| <= {worst:.1e}")
    assert worst < 1e-3


if __name__ == "__main__":
    test_numba_matches_numpy()
    test_numba_lines_are_lines_of_E()
    print("OK")
