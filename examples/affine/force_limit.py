"""Force limit: two identical grounded levers under gravity, each held level by
the same servo, one with an force limit below the lever's weight torque.

Headless mode prints both levers' angle and applied torque over time. Polyscope
mode shows the two levers side by side.

Usage:
    python examples/affine/force_limit.py                # polyscope
    python examples/affine/force_limit.py --no-viewer    # print the angles
    python examples/affine/force_limit.py --force-limit 12
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import trusty

LENGTH, HALF_WIDTH, DENSITY = 1.0, 0.12, 50.0
STIFFNESS = 400.0
GRAVITY = 9.81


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


def lever_mass():
    side = 2 * HALF_WIDTH
    return DENSITY * LENGTH * side * side


def hinge_inertia():
    side = 2 * HALF_WIDTH
    return lever_mass() * (LENGTH**2 + side**2) / 12 + lever_mass() * (LENGTH / 2) ** 2


def add_lever(world, center, force_limit):
    V, F = make_box(center, (LENGTH / 2, HALF_WIDTH, HALF_WIDTH))
    body = trusty.affine.add_affine_body(world, V, F, density=DENSITY, stiffness=1e8)
    cx, cy, cz = center
    hinge = trusty.affine.add_revolute_joint(
        world, body, (cx - LENGTH / 2, cy - HALF_WIDTH, cz),
        (cx - LENGTH / 2, cy + HALF_WIDTH, cz), stiffness=1e8)
    drive = trusty.actuators.add_joint_actuator(
        world, hinge, stiffness=STIFFNESS,
        damping=2.0 * math.sqrt(STIFFNESS * hinge_inertia()),
        force_limit=force_limit)
    return body, hinge, drive


def build(force_limit, backend, dt):
    world = trusty.World(backend=backend,
                         timestep=dt,
                         gravity=(0.0, 0.0, -GRAVITY),
                         newton=trusty.NewtonConfig(max_iters=60))
    unlimited = add_lever(world, (0.0, -0.5, 2.0), force_limit=math.inf)
    limited = add_lever(world, (0.0, 0.5, 2.0), force_limit=force_limit)
    weight_torque = lever_mass() * GRAVITY * LENGTH / 2
    print(f"Weight torque {weight_torque:.2f} N*m about each hinge; the limited servo "
          f"pushes at most {force_limit:.2f} N*m, so its lever swings about "
          f"{math.acos(min(force_limit / weight_torque, 1.0)):.3f} rad.")
    return world, unlimited, limited


def run_headless(world, unlimited, limited, steps, dt):
    for i in range(steps):
        world.step()
        if (i + 1) % 25 == 0:
            line = "  ".join(
                f"{name} {trusty.affine.joint_position(world, hinge):+.3f} rad "
                f"{trusty.actuators.joint_force(world, drive):+6.2f} N*m"
                for name, (_, hinge, drive) in (("unlimited", unlimited), ("limited", limited)))
            print(f"  t={(i + 1) * dt:5.2f} s  {line}")


def run_polyscope(world, unlimited, limited, steps, dt):
    try:
        import polyscope as ps
        import polyscope.imgui as psim
    except ImportError:
        print("polyscope not installed (pip install polyscope); falling back to headless.")
        run_headless(world, unlimited, limited, steps, dt)
        return

    ps.init()
    ps.set_up_dir("z_up")
    ps.set_ground_plane_mode("shadow_only")
    meshes = []
    for name, (body, hinge, drive), color in (("unlimited", unlimited, (0.3, 0.55, 0.85)),
                                              ("limited", limited, (0.85, 0.4, 0.3))):
        V = trusty.affine.surface_positions(world, body)
        _, F = trusty.surface.mesh(world, body)
        m = ps.register_surface_mesh(name, np.asarray(V), np.asarray(F))
        m.set_color(color)
        meshes.append((name, body, hinge, drive, m))

    state = {"i": 0, "playing": False}

    def advance():
        if state["i"] < steps:
            world.step()
            state["i"] += 1
            for _, body, _, _, m in meshes:
                m.update_vertex_positions(np.asarray(trusty.affine.surface_positions(world, body)))

    def callback():
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if psim.Button("step"):
            advance()
        elif state["playing"]:
            advance()
        for name, _, hinge, drive, _ in meshes:
            psim.Text(f"{name}: {trusty.affine.joint_position(world, hinge):+.3f} rad, "
                      f"{trusty.actuators.joint_force(world, drive):+.2f} N*m")

    ps.set_user_callback(callback)
    ps.show()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--force-limit", type=float, default=8.0,
                   help="the limited servo's torque cap (N*m)")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--backend", choices=["auto", "cpu", "cuda", "accelerate"], default="auto")
    p.add_argument("--no-viewer", action="store_true")
    args = p.parse_args()

    dt = 0.01
    world, unlimited, limited = build(args.force_limit, args.backend, dt)
    if args.no_viewer:
        run_headless(world, unlimited, limited, args.steps, dt)
        return
    run_polyscope(world, unlimited, limited, args.steps, dt)


if __name__ == "__main__":
    main()
