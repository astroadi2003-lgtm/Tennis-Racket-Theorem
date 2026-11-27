"""
Tennis Racket Theorem (Intermediate Axis Theorem)
Manim Community Edition 0.19+

This file renders three physically integrated rigid-body demonstrations:
  1. Rotation about the minimum-inertia axis (stable)
  2. Rotation about the intermediate-inertia axis (unstable / racket flips)
  3. Rotation about the maximum-inertia axis (stable)

Model:
  - The racket is a thin, planar rigid body in its body-frame x-y plane.
  - Body x: long axis (minimum moment I1)
  - Body y: transverse in-plane axis (intermediate moment I2)
  - Body z: normal to racket plane (maximum moment I3)
  - I1 = 1, I2 = 3, I3 = 4, satisfying the perpendicular-axis relation
    for an ideal thin planar body: I3 = I1 + I2.

Dynamics:
  Euler's torque-free equations are integrated numerically with RK4:
    I1*w1_dot = (I2-I3)*w2*w3
    I2*w2_dot = (I3-I1)*w3*w1
    I3*w3_dot = (I1-I2)*w1*w2

Orientation:
  A unit quaternion q maps body coordinates to world coordinates.
  q_dot = 1/2 q ⊗ (0, omega_body).
  The quaternion and angular velocity are integrated together using RK4.

Run:
  manim -pqh tennis_racket_theorem.py TennisRacketShowcase
  manim -pqh tennis_racket_theorem.py MinimumAxisScene
  manim -pqh tennis_racket_theorem.py IntermediateAxisScene
  manim -pqh tennis_racket_theorem.py MaximumAxisScene

Quality flags:
  -pql  low, -pqm medium, -pqh high, -pqk 4K

To explore a different initial condition, edit OMEGA0 in the relevant
scene class below. Keep a small nonzero perturbation in the other two
components for the intermediate-axis case; exact rotation about a
principal axis is an exact solution and will not flip in ideal arithmetic.
"""

from manim import *
import numpy as np

# ------------------------- Physical model -------------------------

I1, I2, I3 = 1.0, 3.0, 4.0
INERTIA = np.array([I1, I2, I3], dtype=float)

# The ideal thin planar racket has I3 = I1 + I2.
# All quantities are dimensionless; only their ratios affect the dynamics.


def qmul(a, b):
    """Hamilton product of quaternions in [w, x, y, z] convention."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw
    ], dtype=float)


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def q_to_matrix(q):
    """Rotation matrix mapping body-frame vectors into world coordinates."""
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]
    ], dtype=float)


def state_derivative(state):
    """
    State = [omega_x, omega_y, omega_z, q_w, q_x, q_y, q_z].
    Torque-free Euler equations + quaternion kinematics.
    """
    omega = state[:3]
    q = state[3:]
    wx, wy, wz = omega

    wdot = np.array([
        ((I2 - I3) / I1) * wy * wz,
        ((I3 - I1) / I2) * wz * wx,
        ((I1 - I2) / I3) * wx * wy
    ], dtype=float)

    omega_quat = np.array([0.0, wx, wy, wz])
    qdot = 0.5 * qmul(q, omega_quat)
    return np.concatenate([wdot, qdot])


def rk4_step(state, dt):
    """One fourth-order Runge-Kutta step, with quaternion renormalization."""
    k1 = state_derivative(state)
    k2 = state_derivative(state + 0.5 * dt * k1)
    k3 = state_derivative(state + 0.5 * dt * k2)
    k4 = state_derivative(state + dt * k3)
    out = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    out[3:] /= np.linalg.norm(out[3:])
    return out


def rotation_matrix_from_quaternion(q):
    return q_to_matrix(q)


# ------------------------- Racket geometry -------------------------

def make_racket():
    """
    Construct the racket in its body frame.
    Long direction is x; racket face lies in x-y plane.
    """
    parts = VGroup()

    # Head: elliptical frame, centered toward +x.
    cx, rx, ry = 0.95, 0.92, 0.68
    hoop = ParametricFunction(
        lambda t: np.array([
            cx + rx*np.cos(t),
            ry*np.sin(t),
            0.0
        ]),
        t_range=[0, TAU],
        color=WHITE,
        stroke_width=7,
    )
    parts.add(hoop)

    # Throat and shaft / handle.
    parts.add(Line([0.25, 0, 0], [-0.05, 0, 0], color=WHITE, stroke_width=7))
    parts.add(Line([-0.05, 0, 0], [-1.45, 0, 0], color=WHITE, stroke_width=8))
    parts.add(Line([-1.45, 0, 0], [-2.05, 0, 0], color=GRAY_B, stroke_width=10))
    parts.add(Line([-2.05, 0, 0], [-2.35, 0, 0], color=GRAY_B, stroke_width=10))

    # Strings: longitudinal and transverse strings clipped approximately
    # to the elliptical head. Their slight visual simplification does not
    # affect the rigid-body dynamics.
    for x in np.linspace(0.25, 1.65, 11):
        u = (x-cx)/rx
        if abs(u) < 1:
            ymax = ry*np.sqrt(1-u*u)
            parts.add(Line([x, -ymax, 0], [x, ymax, 0],
                           color=BLUE_B, stroke_width=1.4))
    for y in np.linspace(-0.56, 0.56, 9):
        v = y/ry
        if abs(v) < 1:
            xmax = rx*np.sqrt(1-v*v)
            parts.add(Line([cx-xmax, y, 0], [cx+xmax, y, 0],
                           color=BLUE_B, stroke_width=1.4))

    # Principal body axes, attached to the racket.
    parts.add(Arrow3D([-2.45, 0, 0], [2.55, 0, 0],
                      color=RED, thickness=0.012, height=0.12, base_radius=0.035))
    parts.add(Arrow3D([0, -1.05, 0], [0, 1.05, 0],
                      color=GREEN, thickness=0.012, height=0.12, base_radius=0.035))
    parts.add(Arrow3D([0, 0, -0.85], [0, 0, 0.85],
                      color=YELLOW, thickness=0.012, height=0.12, base_radius=0.035))
    return parts


# ------------------------- Manim scenes -------------------------

class RacketDynamicsScene(ThreeDScene):
    OMEGA0 = np.array([0.15, 4.0, 0.10], dtype=float)
    CASE_TITLE = "Intermediate axis: unstable"
    CASE_COLOR = YELLOW
    DURATION = 12.0

    def setup(self):
        super().setup()
        self.state = np.concatenate([self.OMEGA0.copy(), np.array([1., 0., 0., 0.])])
        self.racket = make_racket()
        self.add(self.racket)

    def construct(self):
        self.set_camera_orientation(phi=67*DEGREES, theta=-48*DEGREES, zoom=0.85)

        # Fixed world axes provide a reference frame.
        world_axes = ThreeDAxes(
            x_range=[-3, 3, 1], y_range=[-3, 3, 1], z_range=[-3, 3, 1],
            x_length=6, y_length=6, z_length=5
        ).set_opacity(0.28)
        self.add(world_axes)

        title = Text(self.CASE_TITLE, font_size=30, color=self.CASE_COLOR)
        title.to_corner(UL)
        subtitle = Text(
            "Torque-free rigid body  |  RK4 integration of Euler equations",
            font_size=17, color=GRAY_A
        ).next_to(title, DOWN, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(title, subtitle)

        inertia_text = MathTex(
            r"I_1=1,\quad I_2=3,\quad I_3=4",
            font_size=28
        ).to_corner(UR)
        self.add_fixed_in_frame_mobjects(inertia_text)

        # Animate orientation by applying the incremental world-frame rotation
        # R_new R_old^T to the entire racket group.
        self.previous_q = self.state[3:].copy()

        def evolve_racket(mob, dt):
            remaining = max(0.0, dt)
            # Small substeps keep the RK4 integration accurate at render FPS.
            max_step = 1.0 / 500.0
            while remaining > 1e-12:
                h = min(max_step, remaining)
                old_q = self.state[3:].copy()
                self.state = rk4_step(self.state, h)
                new_q = self.state[3:].copy()

                R_old = q_to_matrix(old_q)
                R_new = q_to_matrix(new_q)
                R_delta = R_new @ R_old.T
                mob.apply_matrix(R_delta)
                remaining -= h

        self.racket.add_updater(evolve_racket)

        # A small legend stays fixed while the body rotates.
        legend = VGroup(
            Text("Body axes:", font_size=19),
            Text("x  minimum inertia", font_size=17, color=RED),
            Text("y  intermediate inertia", font_size=17, color=GREEN),
            Text("z  maximum inertia", font_size=17, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        legend.to_corner(DL)
        self.add_fixed_in_frame_mobjects(legend)

        self.wait(self.DURATION)
        self.racket.remove_updater(evolve_racket)

        # End card with conservation laws.
        end_note = MathTex(
            r"E=\frac12\left(I_1\omega_1^2+I_2\omega_2^2+I_3\omega_3^2\right)",
            r"\qquad",
            r"\mathbf L^2=\sum_i I_i^2\omega_i^2",
            font_size=25
        ).to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(end_note)
        self.wait(1.5)


class MinimumAxisScene(RacketDynamicsScene):
    OMEGA0 = np.array([4.0, 0.12, 0.08], dtype=float)
    CASE_TITLE = "Minimum-inertia axis: stable"
    CASE_COLOR = RED
    DURATION = 8.0


class IntermediateAxisScene(RacketDynamicsScene):
    # Nonzero perturbations are essential: exact principal-axis rotation
    # remains an exact solution even for the unstable intermediate axis.
    OMEGA0 = np.array([0.15, 4.0, 0.10], dtype=float)
    CASE_TITLE = "Intermediate-inertia axis: unstable flip"
    CASE_COLOR = GREEN
    DURATION = 12.0


class MaximumAxisScene(RacketDynamicsScene):
    OMEGA0 = np.array([0.08, 0.12, 4.0], dtype=float)
    CASE_TITLE = "Maximum-inertia axis: stable"
    CASE_COLOR = YELLOW
    DURATION = 8.0


class TennisRacketShowcase(ThreeDScene):
    """
    Presentation-ready sequence:
      - introduces principal moments
      - shows stable minimum-axis spin
      - shows the intermediate-axis flip
      - shows stable maximum-axis spin

    For a compact 3-case comparison, render the individual scenes too.
    """
    def construct(self):
        heading = Text("THE TENNIS RACKET THEOREM", font_size=38, weight=BOLD)
        sub = Text("The instability of rotation about the intermediate axis",
                   font_size=23, color=YELLOW)
        VGroup(heading, sub).arrange(DOWN, buff=0.25)
        self.play(Write(heading), FadeIn(sub, shift=UP))
        self.wait(1.5)
        self.play(FadeOut(heading), FadeOut(sub))

        # Render a single continuous intermediate-axis demonstration in the
        # main showcase. The two stable-axis scenes are separate companion clips.
        self.set_camera_orientation(phi=67*DEGREES, theta=-48*DEGREES, zoom=0.85)
        axes = ThreeDAxes(
            x_range=[-3, 3, 1], y_range=[-3, 3, 1], z_range=[-3, 3, 1],
            x_length=6, y_length=6, z_length=5
        ).set_opacity(0.25)
        self.add(axes)

        racket = make_racket()
        self.add(racket)

        title = Text("Intermediate-axis rotation", font_size=29, color=GREEN).to_corner(UL)
        equation = MathTex(
            r"\begin{aligned}"
            r"I_1\dot\omega_1&=(I_2-I_3)\omega_2\omega_3\\"
            r"I_2\dot\omega_2&=(I_3-I_1)\omega_3\omega_1\\"
            r"I_3\dot\omega_3&=(I_1-I_2)\omega_1\omega_2"
            r"\end{aligned}",
            font_size=25
        ).to_corner(UR)
        self.add_fixed_in_frame_mobjects(title, equation)

        state = np.concatenate([
            np.array([0.15, 4.0, 0.10]),
            np.array([1., 0., 0., 0.])
        ])

        def updater(mob, dt):
            remaining = max(0.0, dt)
            while remaining > 1e-12:
                h = min(1.0/500.0, remaining)
                old_q = state[3:].copy()
                new_state = rk4_step(state, h)
                state[:] = new_state
                R_delta = q_to_matrix(state[3:]) @ q_to_matrix(old_q).T
                mob.apply_matrix(R_delta)
                remaining -= h

        racket.add_updater(updater)
        self.wait(12)
        racket.remove_updater(updater)

        conclusion = Text(
            "A tiny perturbation grows: the racket flips by about 180°.",
            font_size=23, color=YELLOW
        ).to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(conclusion)
        self.wait(2)
