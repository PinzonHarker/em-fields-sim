"""Piecewise constant-force trajectories.

Units: c = 1. Everything is 3D (3-component vectors) even though the first
visualization is a 2D plane.

Convention for "acceleration"
-----------------------------
Each segment is defined by a vector A = d(γβ)/dt (force / m·c).
- At low speeds (γ ≈ 1) it equals the usual acceleration a = dβ/dt.
- With constant A, γβ grows linearly and |β| < 1 always (c is never
  exceeded). The position is obtained in closed form (exact), with no
  numerical integration.

A sudden change of A (from one segment to the next) is physically fine
(the force switches abruptly) and produces a well-defined radiation pulse.
What cannot exist is an instantaneous change of velocity (infinite force):
to stop the charge, use `brake(duration)`.
"""
import numpy as np

_EPS = 1e-10


def _advance(x0, u0, A, dt):
    """State (x, u = γβ) after a time dt under constant force A. Exact.

    x0, u0, A: arrays (..., 3);  dt: array (...).
    """
    dt = np.asarray(dt, float)
    d = dt[..., None]
    u = u0 + A * d

    Am = np.linalg.norm(A, axis=-1)
    active = Am > _EPS
    Am_s = np.where(active, Am, 1.0)
    Ah = A / Am_s[..., None]                      # force direction
    u0p = np.sum(u0 * Ah, axis=-1)                # parallel component
    u0t = u0 - u0p[..., None] * Ah                # perpendicular component
    s = 1.0 + np.sum(u0t ** 2, axis=-1)
    rs = np.sqrt(s)
    upar = u0p + Am_s * dt
    g = np.sqrt(s + upar ** 2)
    g0 = np.sqrt(s + u0p ** 2)

    # ∫ u_par/γ dt = (γ-γ0)/|A|  =  dt (u_par+u0_par)/(γ+γ0)   (stable form)
    par = dt * (upar + u0p) / (g + g0)
    # ∫ u_perp/γ dt = u_perp/|A| · [asinh(u_par/√s)]
    perp = (np.arcsinh(upar / rs) - np.arcsinh(u0p / rs)) / Am_s
    x_active = x0 + Ah * par[..., None] + u0t * perp[..., None]

    g_init = np.sqrt(1.0 + np.sum(u0 ** 2, axis=-1))
    x_free = x0 + u0 / g_init[..., None] * d      # segment with no force
    x = np.where(active[..., None], x_active, x_free)
    return x, u


class Trajectory:
    """Trajectory of a point charge built from successive segments."""

    def __init__(self, x0=(0.0, 0.0, 0.0), beta0=(0.0, 0.0, 0.0)):
        self._x_init = np.asarray(x0, float)
        b0 = np.asarray(beta0, float)
        if np.linalg.norm(b0) >= 1:
            raise ValueError("|beta0| must be < 1")
        self._u_init = b0 / np.sqrt(1.0 - b0 @ b0)
        self._x = self._x_init.copy()
        self._u = self._u_init.copy()
        self._t = 0.0
        self.segments = []        # dicts: t0, t1, A, label
        self._rebuild()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def force(self, A, duration, label="acceleration"):
        """Segment with constant A = d(γβ)/dt (3-component vector)."""
        A = np.asarray(A, float)
        if A.shape != (3,):
            raise ValueError("A must have 3 components (use z=0 in 2D)")
        if duration <= 0:
            raise ValueError("duration must be positive")
        self._push(A, duration, label)
        self._rebuild()
        return self

    def _push(self, A, duration, label):
        """Append a segment without rebuilding the lookup tables."""
        x1, u1 = _advance(self._x, self._u, A, duration)
        self.segments.append(dict(t0=self._t, t1=self._t + duration,
                                  A=np.array(A, float), label=label))
        self._x, self._u, self._t = x1, u1, self._t + duration

    def restoring(self, k, center, duration, dt=0.01, label="restoring force"):
        """Restoring force  A = d(γβ)/dt = -k (x - center),  integrated for `duration`.

        This is the relativistic oscillator: the force is -k·(x - center) and the
        momentum is γβ, so |β| < 1 always. For small amplitudes the angular
        frequency is ω = √k (with c = 1; k has units 1/time²); at large amplitude
        the period gets slightly longer.

        The force is approximated by many short constant-force segments (each exact),
        with the force evaluated at the midpoint of the segment (second order), so the
        error is ~ (ω·dt)²; with the default dt = 0.01 it is far below visual level.
        """
        center = np.asarray(center, float)
        n = int(round(duration / dt))
        h = duration / n
        for _ in range(n):
            xm, _ = _advance(self._x, self._u, -k * (self._x - center), h / 2)   # predictor
            self._push(-k * (xm - center), h, label)
        self._rebuild()
        return self

    def circular(self, radius, omega, duration, center=(0.0, 0.0, 0.0), ramp=0.0, dt=0.005,
                 label="circular motion"):
        """Circular motion in the xy plane at angular speed `omega` (counter-clockwise if > 0).

        The charge must be at rest on the circle (at distance `radius` from `center`) when the
        call starts. Speed β = |omega|·radius (must be < 1). With `ramp` > 0 the angular speed
        grows smoothly from 0 to `omega` during the first `ramp` time units (smoothstep), so
        there is no abrupt start; the rest of `duration` is uniform circular motion.

        The momentum γβ follows the circle exactly at every step (the force is the centripetal
        force plus, during the ramp, the tangential one); each step is a constant-force segment
        (exact), so the path deviates from the circle only by O(dt²).
        """
        center = np.asarray(center, float)
        r0 = self._x - center
        if np.linalg.norm(self._u) > 1e-9 or abs(np.linalg.norm(r0[:2]) - radius) > 1e-9 or abs(r0[2]) > 1e-9:
            raise ValueError("circular(): start at rest on the circle (|x - center| = radius, z = 0)")
        if abs(omega) * radius >= 1:
            raise ValueError("|omega|*radius must be < 1")
        n = int(round(duration / dt))
        h = duration / n
        theta = float(np.arctan2(r0[1], r0[0]))
        sgn = 1.0 if omega >= 0 else -1.0

        def smooth(t):
            if ramp <= 0 or t >= ramp:
                return 1.0
            s = t / ramp
            return s * s * (3 - 2 * s)

        t_local = 0.0
        for _ in range(n):
            w_mid = omega * smooth(t_local + 0.5 * h)
            th_new = theta + w_mid * h                     # (midpoint rule for the angle)
            w_new = omega * smooth(t_local + h)
            beta = abs(w_new) * radius
            u_t = beta / np.sqrt(1.0 - beta * beta)
            u_new = u_t * sgn * np.array([-np.sin(th_new), np.cos(th_new), 0.0])
            self._push((u_new - self._u) / h, h, label if (ramp <= 0 or t_local >= ramp) else "spin-up")
            theta, t_local = th_new, t_local + h
        self._rebuild()
        return self

    def coast(self, duration, label="constant velocity"):
        """No force: constant velocity."""
        return self.force((0.0, 0.0, 0.0), duration, label)

    def rest(self, duration, label="rest"):
        """Stay still (requires the charge to be at rest already)."""
        if np.linalg.norm(self._u) > 1e-9:
            raise ValueError("the charge is moving: call brake() before rest()")
        return self.force((0.0, 0.0, 0.0), duration, label)

    def brake(self, duration, label="braking"):
        """Force opposite to the velocity; reaches exact rest at the end."""
        return self.force(-self._u / duration, duration, label)

    def change_velocity(self, beta_final, duration, label="velocity change"):
        """Go to the velocity beta_final (vector, |β| < 1) with constant force."""
        b = np.asarray(beta_final, float)
        if np.linalg.norm(b) >= 1:
            raise ValueError("|beta_final| must be < 1")
        u_f = b / np.sqrt(1.0 - b @ b)
        return self.force((u_f - self._u) / duration, duration, label)

    @property
    def t_end(self):
        """Time at which the last defined segment ends."""
        return self._t

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def _rebuild(self):
        tlook = [-np.inf] + [s["t0"] for s in self.segments] + [self._t]
        # state at the start of each piece: initial, each segment, free tail
        tref, X, U, A = [0.0], [self._x_init], [self._u_init], [np.zeros(3)]
        x, u = self._x_init.copy(), self._u_init.copy()
        for s in self.segments:
            tref.append(s["t0"]); X.append(x); U.append(u); A.append(s["A"])
            x, u = _advance(x, u, s["A"], s["t1"] - s["t0"])
        tref.append(self._t); X.append(x); U.append(u); A.append(np.zeros(3))
        self._tlook = np.array(tlook)
        self._tref = np.array(tref)
        self._X, self._U, self._A = np.array(X), np.array(U), np.array(A)
        g0 = np.sqrt(1.0 + self._u_init @ self._u_init)
        self.beta_initial = float(np.linalg.norm(self._u_init) / g0)

    def state(self, t):
        """Return (x, β, β̇) at times t (array of any shape)."""
        t = np.asarray(t, float)
        i = np.searchsorted(self._tlook, t, side="right") - 1
        x, u = _advance(self._X[i], self._U[i], self._A[i], t - self._tref[i])
        A = self._A[i]
        g = np.sqrt(1.0 + np.sum(u * u, axis=-1))[..., None]
        beta = u / g
        bdot = A / g - u * np.sum(u * A, axis=-1)[..., None] / g ** 3
        return x, beta, bdot

    def profile(self, t):
        """(|β|, |A|) at times t; used to plot the motion 'program'."""
        t = np.asarray(t, float)
        _, beta, _ = self.state(t)
        i = np.searchsorted(self._tlook, t, side="right") - 1
        return np.linalg.norm(beta, axis=-1), np.linalg.norm(self._A[i], axis=-1)
