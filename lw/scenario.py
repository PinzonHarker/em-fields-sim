"""A scenario groups the charges and the visualization window."""
from dataclasses import dataclass


@dataclass
class Scenario:
    charges: list
    xlim: tuple = (-9.0, 13.0)
    ylim: tuple = (-6.2, 6.2)
    duration: float = None          # total time to simulate (c = 1)
    title: str = "Field of a point charge (Liénard–Wiechert)"

    def __post_init__(self):
        if self.duration is None:
            self.duration = max(c.traj.t_end for c in self.charges) + 10.0
