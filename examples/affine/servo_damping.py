"""Servo damping: two identical grounded hinges given the same step command, one
servo undamped and one critically damped.

A joint actuator is a spring toward its target. Without damping, a step command
sets the bar ringing about the target; the only decay is what the time
integrator itself dissipates. The damped servo adds a torque `-damping * rate`
on the hinge rate. At `damping = 2 sqrt(stiffness * I)`, with `I` the bar's
moment of inertia about the hinge, it is critically damped: it reaches the
target as fast as it can without overshooting.

Headless mode prints both bars' angle over time and their overshoot. Polyscope
mode shows the two bars side by side.

Usage:
    python examples/affine/servo_damping.py                # polyscope
    python examples/affine/servo_damping.py --no-viewer    # print the overshoot
    python examples/affine/servo_damping.py --damping-ratio 0.3
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import trusty

LENGTH, HALF_WIDTH, DENSITY = 1.0, 0.12, 50.0
STIFFNESS = 50.0     # servo gain (N*m/rad)
TARGET = 0.8         # rad


def make_box(center, half):
    h = np.asarray(half, dtype=np.float64)
    V = np.array(
        [[-h[0], -h[1], -h[2]], [h[0], -h[1], -h[2]],
         [h[0], h[1], -h[2]],   [-h[0], h[1], -h[2]],
         [-h[0], -h[1], h[2]],  [h[0], -h[1], h[2]],
         [h[0], h[1], h[2]],    [-h[0], h[1], h[2]]],
        dtype=np.float64,
    ) + np.asarray(center, dtype=np.float64)
    F = np.array(
        [[4, 5, 6], [4, 6, 7], [0, 3, 2], [0, 2, 1],
         [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3],
         [3, 7, 6], [3, 6, 2], [0, 1, 5], [0, 5, 4]],
        dtype=np.int32,
    )
    return V, F


def hinge_inertia():
    """The bar's moment of inertia about a hinge across one end (kg*m^2)."""
    side = 2 * HALF_WIDTH
    mass = DENSITY * LENGTH * side * side
    return mass * (LENGTH**2 + side**2) / 12 + mass * (LENGTH / 2) ** 2


def add_servoed_bar(world, center, damping):
    """A bar grounded by a y-axis hinge at its left end, servoed with `damping`."""
    V, F = make_box(center, (LENGTH / 2, HALF_WIDTH, HALF_WIDTH))
    body = trusty.affine.add_affine_body(world, V, F, density=DENSITY, stiffness=1e8)
    cx, cy, cz = center
    hinge = trusty.affine.add_revolute_joint(
        world, body, (cx - LENGTH / 2, cy - HALF_WIDTH, cz),
        (cx - LENGTH / 2, cy + HALF_WIDTH, cz), stiffness=1e8)
    drive = trusty.actuators.add_joint_actuator(world, hinge, stiffness=STIFFNESS,
                                             damping=damping)
    return body, hinge, drive


def build(damping_ratio, backend, dt):
    world = trusty.World(backend=backend,
                         timestep=dt,
                         gravity=(0.0, 0.0, 0.0),  # the servo alone, so the contrast is clean
                         newton=trusty.NewtonConfig(max_iters=60))
    critical = 2.0 * math.sqrt(STIFFNESS * hinge_inertia())
    damping = damping_ratio * critical
    undamped = add_servoed_bar(world, (0.0, -0.5, 2.0), damping=0.0)
    damped = add_servoed_bar(world, (0.0, 0.5, 2.0), damping=damping)
    for _, _, drive in (undamped, damped):
        trusty.actuators.set_joint_target(world, drive, TARGET)
    print(f"Two hinges stepped to {TARGET:.2f} rad: undamped, and damping "
          f"{damping:.2f} N*m*s/rad ({damping_ratio:.2f} of critical {critical:.2f}).")
    return world, undamped, damped


def run_headless(world, undamped, damped, steps, dt):
    peaks = [0.0, 0.0]
    for i in range(steps):
        world.step()
        angles = [trusty.affine.joint_position(world, hinge)
                  for _, hinge, _ in (undamped, damped)]
        peaks = [max(p, a) for p, a in zip(peaks, angles)]
        if (i + 1) % 25 == 0:
            print(f"  t={(i + 1) * dt:5.2f} s  undamped {angles[0]:+.3f}  "
                  f"damped {angles[1]:+.3f} rad")
    for name, peak in zip(("undamped", "damped"), peaks):
        print(f"{name:9s} overshoot = {max(peak - TARGET, 0.0) / TARGET:6.1%}")


def run_polyscope(world, undamped, damped, steps, dt):
    try:
        import polyscope as ps
        import polyscope.imgui as psim
    except ImportError:
        print("polyscope not installed (pip install polyscope); falling back to headless.")
        run_headless(world, undamped, damped, steps, dt)
        return

    ps.init()
    ps.set_up_dir("z_up")
    ps.set_ground_plane_mode("shadow_only")
    meshes = []
    for name, (body, hinge, _), color in (("undamped", undamped, (0.85, 0.4, 0.3)),
                                          ("damped", damped, (0.3, 0.55, 0.85))):
        V = trusty.affine.surface_positions(world, body)
        _, F = trusty.surface.mesh(world, body)
        m = ps.register_surface_mesh(name, np.asarray(V), np.asarray(F))
        m.set_color(color)
        meshes.append((body, hinge, m))

    state = {"i": 0, "playing": False}

    def advance():
        if state["i"] < steps:
            world.step()
            state["i"] += 1
            for body, _, m in meshes:
                m.update_vertex_positions(np.asarray(trusty.affine.surface_positions(world, body)))

    def callback():
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if psim.Button("step"):
            advance()
        elif state["playing"]:
            advance()
        psim.Text(f"target: {TARGET:+.2f} rad")
        for name, (_, hinge, _) in zip(("undamped (red)", "damped (blue)"), meshes):
            psim.Text(f"{name}: {trusty.affine.joint_position(world, hinge):+.3f} rad")

    ps.set_user_callback(callback)
    ps.show()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--damping-ratio", type=float, default=1.0,
                   help="damping as a fraction of critical; below 1 the damped bar "
                        "still overshoots, above 1 it creeps to the target")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    p.add_argument("--no-viewer", action="store_true")
    args = p.parse_args()

    dt = 0.01
    world, undamped, damped = build(args.damping_ratio, args.backend, dt)
    if args.no_viewer:
        run_headless(world, undamped, damped, args.steps, dt)
        return
    run_polyscope(world, undamped, damped, args.steps, dt)


if __name__ == "__main__":
    main()
