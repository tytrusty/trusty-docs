"""A two-armed robot, its base welded in place, waves its arms while a pit of balls is dropped
onto it in an open box.

Usage:
    python examples/affine/articulation.py                       # polyscope
    python examples/affine/articulation.py --no-viewer --grid 5,6,3
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import make_sphere  # noqa: E402

ACTUATOR_STIFFNESS = 5.0e3   # N*m/rad
JOINT_LIMIT_K      = 5.0e3
BALL_DENSITY       = 150.0   # kg/m^3
BALL_STIFFNESS     = 1.0e7   # Pa
ROBOT_COLOR        = (0.7, 0.7, 0.75)


def build(gravity, backend, actuate, contact, grid, broadphase):
    model = trusty.robots.load(
        trusty.assets.download("affine_sample") / "affine_sample.urdf")

    contact_cfg = trusty.contact.Config()
    friction_mu = 0.0
    if contact:
        friction_mu = 0.3
        contact_cfg = trusty.contact.Config(
            dhat=5e-3,
            broadphase={
                "affine":    trusty.contact.BroadphaseKind.AffineRelative,
                "two-level": trusty.contact.BroadphaseKind.TwoLevel,
                "flat":      trusty.contact.BroadphaseKind.FlatQbvh,
            }[broadphase],
        )

    world = trusty.World(backend=backend,
                         timestep=0.01,
                         gravity=(0.0, 0.0, -gravity),
                         newton=trusty.NewtonConfig(max_iters=200),
                         time_stepping="bdf2")
    if contact:
        trusty.contact.enable(world, contact_cfg)

    model = replace(model, base=trusty.robots.Base.Fixed, links={
        name: replace(link, friction_mu=friction_mu) for name, link in model.links.items()})
    if actuate:
        model = replace(model, actuators=[
            trusty.robots.Actuator(j.name, j.name, trusty.robots.ActuatorType.Position,
                                   ACTUATOR_STIFFNESS)
            for j in model.joints if np.isfinite(j.lower) and j.lower < j.upper])
    robot = trusty.robots.add_robot(
        world, model, base_pose=np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.3],
                                          [0, 0, 0, 1]]),
        limit_stiffness=JOINT_LIMIT_K, revolute_limit_margin=0.1)

    limits = {j.name: (j.lower, j.upper) for j in model.joints}
    actuators = [(drive, 0.5 * min(abs(limits[name][0]), abs(limits[name][1])), 0.5 * k)
                 for k, (name, drive) in enumerate(robot.actuators.items())]

    render = [(name, ROBOT_COLOR, body) for name, body in robot.bodies.items()]
    surfaces = [np.asarray(trusty.affine.surface_positions(world, body))
                for body in robot.bodies.values()]
    lo_xyz = np.min([V.min(0) for V in surfaces], axis=0)
    hi_xyz = np.max([V.max(0) for V in surfaces], axis=0)

    n_balls = 0
    if contact:
        m = 0.18
        box_lo = lo_xyz - np.array([m, m, 0.0])
        box_hi = hi_xyz + np.array([m, m, 0.0])
        floor_z = float(lo_xyz[2] - 0.05)
        planes = [((0, 0, floor_z),        (0, 0, 1)),
                  ((box_hi[0], 0, 0),      (-1, 0, 0)),
                  ((box_lo[0], 0, 0),      (1, 0, 0)),
                  ((0, box_hi[1], 0),      (0, -1, 0)),
                  ((0, box_lo[1], 0),      (0, 1, 0))]
        for o, n in planes:
            trusty.contact.add_plane(
                world, np.array(o, float), np.array(n, float), friction_mu=friction_mu)

        r = 0.07
        nx, ny, nz = grid
        xs = np.linspace(box_lo[0] + r + 0.02, box_hi[0] - r - 0.02, nx)
        ys = np.linspace(box_lo[1] + r + 0.02, box_hi[1] - r - 0.02, ny)
        z0 = float(hi_xyz[2]) + 0.15
        palette = [[0.90, 0.30, 0.25], [0.25, 0.55, 0.85], [0.95, 0.75, 0.20],
                   [0.40, 0.75, 0.40], [0.70, 0.45, 0.80]]
        for k in range(nz):
            for ix, x in enumerate(xs):
                for iy, y in enumerate(ys):
                    c = np.array([x, y, z0 + k * 2.3 * r])
                    V, F = make_sphere(r, subdivisions=1)
                    ball = trusty.affine.add_affine_body(
                        world, V + c, F, density=BALL_DENSITY, stiffness=BALL_STIFFNESS,
                        friction_mu=friction_mu)
                    render.append((f"ball_{n_balls}",
                                   palette[(ix + iy + k) % len(palette)], ball))
                    n_balls += 1

    print(f"Built articulation: {len(model.links)} links, {len(model.joints)} joints, "
          f"{len(actuators)} actuators, {n_balls} balls "
          f"(gravity {gravity:g} m/s^2, contact {'on' if contact else 'off'}).")
    return world, actuators, render


def drive(world, actuators, t):
    s = min(1.0, t / 0.5)   # ease in over 0.5 s so the arms start from rest
    ramp = s * s * (3.0 - 2.0 * s)
    for act, amp, phase in actuators:
        trusty.actuators.set_joint_target(world, act, ramp * amp * math.sin(2.5 * t + phase))


# -- run ---------------------------------------------------------------------

def run_headless(world, actuators, render, steps):
    balls = [body for name, _color, body in render if name.startswith("ball")]

    def ball_heights():
        return [float(np.asarray(trusty.affine.surface_positions(world, b)).mean(0)[2]) for b in balls]

    print(f"Running {steps} steps headless...")
    for i in range(steps):
        drive(world, actuators, i * 0.01)
        world.step()
        if (i + 1) % 50 == 0:
            r = world.last_report()
            h = ball_heights()
            pile = f"balls z mean={np.mean(h):+.2f} min={np.min(h):+.2f}" if h else ""
            print(f"  step {i + 1:4d}  iters={r.iterations} "
                  f"res={r.final_residual:.2e}  {pile}")
    print("Done.")


def run_polyscope(world, actuators, render, steps):
    try:
        import polyscope as ps
        import polyscope.imgui as psim
    except ImportError:
        print("polyscope not installed; falling back to headless.")
        run_headless(world, actuators, render, steps)
        return

    ps.init()
    ps.set_up_dir("z_up")
    ps.set_ground_plane_mode("shadow_only")

    meshes = []
    for name, color, body in render:
        V = trusty.affine.surface_positions(world, body)
        _, F = trusty.surface.mesh(world, body)
        m = ps.register_surface_mesh(name, np.asarray(V), np.asarray(F))
        m.set_color(tuple(color))
        meshes.append((body, m))

    state = {"i": 0, "playing": False}

    def advance():
        if state["i"] < steps:
            drive(world, actuators, state["i"] * 0.01)
            world.step()
            state["i"] += 1
            for body, m in meshes:
                m.update_vertex_positions(
                    np.asarray(trusty.affine.surface_positions(world, body)))

    def callback():
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if psim.Button("step") or state["playing"]:
            advance()
        psim.Text(f"step {state['i']} / {steps}")
        r = world.last_report()
        psim.Text(f"solve: iters={r.iterations} res={r.final_residual:.2e}")

    ps.set_user_callback(callback)
    ps.show()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--backend", choices=["auto", "cpu", "accelerate", "cuda"], default="auto")
    p.add_argument("--grid", default="4,6,3",
                   help="ball-pit grid 'nx,ny,nz' dropped onto the robot")
    p.add_argument("--gravity", type=float, default=trusty.constants.standard_gravity,
                   help="gravity magnitude (m/s^2)")
    p.add_argument("--no-actuators", action="store_true")
    p.add_argument("--no-contact", action="store_true",
                   help="turn contact off (no box, no balls)")
    p.add_argument("--no-viewer", action="store_true")
    p.add_argument("--broadphase", choices=["affine", "two-level", "flat"],
                   default="affine",
                   help="contact broadphase")
    args = p.parse_args()

    grid = tuple(int(v) for v in args.grid.split(","))
    world, actuators, render = build(args.gravity, args.backend, not args.no_actuators,
                                     not args.no_contact, grid, args.broadphase)
    if args.no_viewer:
        run_headless(world, actuators, render, args.steps)
    else:
        run_polyscope(world, actuators, render, args.steps)


if __name__ == "__main__":
    main()
