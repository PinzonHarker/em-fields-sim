"""Relativistic oscillator built with Trajectory.restoring()."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lw import Trajectory  # noqa: E402


def test_oscillator_conserves_energy_and_stays_subluminal():
    amp, k = 0.30, (np.pi / 2) ** 2
    tr = Trajectory(x0=(amp, 0.0, 0.0))
    tr.restoring(k=k, center=(0, 0, 0), duration=40.0)
    t = np.linspace(0, 40, 20001)
    x, b, _ = tr.state(t)
    g = 1 / np.sqrt(1 - np.sum(b * b, axis=-1))
    energy = g + 0.5 * k * x[:, 0] ** 2          # γ + ½ k x²  (m = c = 1)
    drift = energy.max() - energy.min()
    print(f"energy drift over ~10 periods: {drift:.1e}; max |β| = {np.abs(b).max():.4f}")
    assert drift < 1e-4
    assert np.abs(b).max() < 1
    assert abs(np.abs(x[:, 0]).max() - amp) < 1e-4   # turning points stay at ±amp


if __name__ == "__main__":
    test_oscillator_conserves_energy_and_stays_subluminal()
    print("OK")
