"""Franka FR3 with two soft Fin Ray fingers picks a ball off a table.

A Fin Ray finger is mounted under each of the hand's fingers, its front flank
facing the other's. The hand reaches down around a ball, squeezes it with a set
force, lifts it and carries it sideways. Pressed by the ball, each flank pushes its ribs back and
curls in again below the ball, so the finger wraps it, where a solid finger
would bend away furthest at its tip. Each Fin Ray is a reduced body: a floating
frame carries it with the hand, and a few displacement modes describe how it
bends. The modes are learned first from the full finger, base clamped, bent by
loads pressed into its front flank at several heights. Headless, the run prints
how far each front flank is pushed out where the ball presses and how far its
tip is, how high the ball was lifted and how far it slipped in the grip.

Usage:
    python examples/robotics/finray_grasp.py                 # polyscope
    python examples/robotics/finray_grasp.py --no-viewer     # headless
    python examples/robotics/finray_grasp.py --record finray_grasp.mp4
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

import trusty
from trusty.robots import franka

import common
import finray_finger as finray
from utils import make_sphere
from pose_control import Trajectory, Waypoint, make_T, min_jerk

TABLE_Z = -0.005
BALL_CENTER = (0.45, 0.0)
BALL_RADIUS = 0.030         # m
BALL_MASS = 0.10            # kg

FINRAY_SCALE = 0.7          # of the finray_finger.py profile, so the ball presses mid-flank
FINRAY_E, FINRAY_NU, FINRAY_RHO = 10e6, 0.45, 1200.0   # soft TPU
FINRAY_MU = 1.0
MODES = 12                  # displacement modes per finger
SNAPSHOT_HEIGHTS = 5        # flank heights loaded to learn the modes
SNAPSHOT_TRACTIONS = (2.5e4, 5e4, 1e5)   # Pa, peak pressure of each flank load
BOND_STIFFNESS = 2e5        # N/m per base node holding each Fin Ray to its hand finger
FLANK_INSET = 0.0025        # m, front flank inside the hand finger's pad, so the pads never touch

GRIP_FORCE = 5.0            # N per finger
SQUEEZE_TIME = 0.6          # s, grip force ramp from zero
PRE_GAP = 0.0015            # m, flank to ball on each side before the squeeze
TIP_CLEAR = 0.003           # m, Fin Ray tips above the table at the grasp
HOVER = 0.08                # m, approach height above the grasp
LIFT = 0.12                 # m
CARRY = 0.20                # m, sideways across the table


def finray_mesh(world, tcp, finger):
    """The Fin Ray profile posed under hand finger body `finger`, front flank vertical and facing
    the grip, with the tool centre point at `tcp` (4, 4).

    @return dict of vertices V (n, 3), tets (m, 4), node indices `base`, `flank` (front flank)
            and `tip` (front flank's tip), `out` (3,) from the grip centre toward this finger,
            `down` (3,) along the flank from base to tip, `length` of the flank (m) and pad
            `bottom` below the tool centre point (m)
    """
    V2, T2 = finray.triangulate_profile()
    V, tets = finray.extrude_tets(V2, T2)
    base = np.flatnonzero(np.abs(V[:, 2]) < 1e-9)
    flank = np.flatnonzero(np.abs(V[:, 0] - finray.front_flank_x(V[:, 2])) < 1e-9)
    tip = flank[V[flank, 2] > finray.LENGTH - 1e-9]
    V[:, 1] -= 0.5 * finray.DEPTH
    V *= FINRAY_SCALE

    origin, down, slide = tcp[:3, 3], tcp[:3, 2], tcp[:3, 1]
    D = np.asarray(trusty.affine.surface_positions(world, finger)) - origin
    out = slide if (D @ slide).mean() > 0 else -slide
    across = np.cross(down, out)
    bottom = (D @ down).max()
    corner = (origin + ((D @ out).min() - FLANK_INSET) * out + bottom * down
              + 0.5 * ((D @ across).min() + (D @ across).max()) * across)
    lean = math.atan2(0.5 * finray.WIDTH, finray.LENGTH)
    R = np.c_[out, across, down] @ Rotation.from_rotvec([0.0, -lean, 0.0]).as_matrix()
    return dict(V=V @ R.T + corner, tets=tets, base=base, flank=flank, tip=tip, out=out,
                down=down, length=FINRAY_SCALE * math.hypot(0.5 * finray.WIDTH, finray.LENGTH),
                bottom=bottom)


def pod_modes(mesh, material, g):
    """(3n, MODES) leading displacement modes of the full finger, base clamped, under flank loads,
    and the (snapshots, n, 3) snapshots.

    Each snapshot is the static shape under a band of pressure across the front flank, pushing
    it out, at one of SNAPSHOT_HEIGHTS heights and SNAPSHOT_TRACTIONS levels.
    """
    world = trusty.World(time_stepping="quasi_static", gravity=(0.0, 0.0, 0.0),
                         newton=trusty.NewtonConfig(max_iters=100))
    body = trusty.fem.add_tet_solid(world, mesh, material, density=FINRAY_RHO)
    trusty.constraints.add_pin(world, body, g["base"].tolist())
    _, F = trusty.surface.mesh(world, body)
    faces = np.flatnonzero(np.isin(F, g["flank"]).all(axis=1))
    X0 = np.asarray(mesh.vertices)
    top = X0[np.intersect1d(g["base"], g["flank"])].mean(axis=0)
    depth = (X0[F[faces]].mean(axis=1) - top) @ g["down"] / g["length"]
    band = 0.35 / (SNAPSHOT_HEIGHTS - 1)
    load = trusty.loads.add_traction_load(world, body, faces.tolist(), np.zeros((len(faces), 3)))
    snapshots = []
    for center in np.linspace(0.15, 0.95, SNAPSHOT_HEIGHTS):
        shape = np.exp(-(((depth - center) / band) ** 2))[:, None] * g["out"]
        for traction in SNAPSHOT_TRACTIONS:
            trusty.loads.set_tractions(world, load, traction * shape)
            world.step()
            snapshots.append((np.asarray(trusty.fem.positions(world, body)) - X0).ravel())
    U, _, _ = np.linalg.svd(np.array(snapshots).T, full_matrices=False)
    return np.asfortranarray(U[:, :MODES]), np.array(snapshots).reshape(len(snapshots), -1, 3)


def add_finray(world, tcp, finger):
    """A reduced Fin Ray body bonded under hand finger body `finger`."""
    g = finray_mesh(world, tcp, finger)
    mesh = trusty.make_tet_mesh(np.ascontiguousarray(g["V"]), g["tets"])
    material = trusty.StableNeoHookean(youngs_modulus=FINRAY_E, poisson_ratio=FINRAY_NU)
    modes, snapshots = pod_modes(mesh, material, g)
    basis = trusty.subspace.Basis.corotated(modes)
    cubature_rule, _ = trusty.subspace.fit_cubature(mesh, material, density=FINRAY_RHO,
                                                    basis=basis, displacement_poses=snapshots)
    body = trusty.subspace.add_tet_body(world, mesh, material, density=FINRAY_RHO, basis=basis,
                                        friction_mu=FINRAY_MU, cubature_rule=cubature_rule)
    trusty.constraints.add_pin(world, body, g["base"].tolist(), to=finger,
                               stiffness=BOND_STIFFNESS)
    trusty.contact.set_self_contact(world, body, False)
    trusty.contact.exclude_body_pair(world, body, finger)
    _, F = trusty.surface.mesh(world, body)
    return dict(g, body=body, faces=F)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common.add_standard_args(p, steps=None, dt=0.01)
    p.add_argument("--force", type=float, default=GRIP_FORCE,
                   help="grip force per finger (N); raising it presses the flanks in further")
    args = p.parse_args()

    world = trusty.World(backend=args.backend, timestep=args.dt, time_stepping="bdf2",
                         newton=trusty.NewtonConfig(max_iters=50))
    trusty.contact.enable(world, common.grasp_contact_config(
        broadphase=trusty.contact.BroadphaseKind.TwoLevel))
    trusty.contact.add_plane(world, np.array([0.0, 0.0, TABLE_Z]), np.array([0.0, 0.0, 1.0]),
                             friction_mu=0.5)
    robot = trusty.robots.add_robot(world, franka.model())
    tcp = trusty.robots.link_poses(world, robot)[franka.TCP_LINK]
    fingers = [add_finray(world, tcp, robot.bodies[link]) for link in franka.FINGER_LINKS]
    positions = lambda f: trusty.subspace.deformed_positions(world, f["body"])

    center = np.array([*BALL_CENTER, TABLE_Z + BALL_RADIUS + common.GRASP_DHAT])
    Vb, Fb = make_sphere(BALL_RADIUS, center, subdivisions=3)
    ball = trusty.affine.add_affine_body(
        world, Vb, Fb, density=BALL_MASS / (4.0 / 3.0 * math.pi * BALL_RADIUS**3),
        friction_mu=0.8)
    ball_center = lambda: np.asarray(trusty.affine.surface_positions(world, ball)).mean(axis=0)

    grasp_z = TABLE_Z + TIP_CLEAR + fingers[0]["length"] + fingers[0]["bottom"]
    at = lambda dz, dy=0.0: make_T(tcp[:3, :3],
                                   [BALL_CENTER[0], BALL_CENTER[1] + dy, grasp_z + dz])
    waypoints = [Waypoint(0.3, name="settle"),
                 Waypoint(1.5, at(HOVER), franka.GRIPPER_OPEN, "approach"),
                 Waypoint(1.0, at(0.0), name="descend"),
                 Waypoint(0.4, gripper=2.0 * (BALL_RADIUS + FLANK_INSET + PRE_GAP), name="close"),
                 Waypoint(SQUEEZE_TIME, name="squeeze"),
                 Waypoint(0.3, name="settle_grip"),
                 Waypoint(1.0, at(LIFT), name="lift"),
                 Waypoint(1.5, at(LIFT, CARRY), name="carry"),
                 Waypoint(0.8, name="hold")]
    trajectory = Trajectory(tcp, franka.GRIPPER_OPEN).add(waypoints)
    controller = trusty.robots.PoseController(world, robot, franka.ARM_JOINTS, franka.TCP_LINK)
    if args.steps is None:
        args.steps = int(np.ceil(sum(w.duration for w in waypoints) / args.dt)) + 1

    rest = [positions(f) for f in fingers]
    stats = dict(lift=0.0, slip=0.0, wall=0.0, steps=0, iters=0, unconverged=0)
    state = {"t": 0.0, "phase": None, "held": None}

    def flank_out(i):
        """How far (m) finger i's front flank is pushed out at most, and its tip, past its base."""
        f = fingers[i]
        d = (positions(f) - rest[i]) @ f["out"]
        d = d - d[f["base"]].mean()
        return d[f["flank"]].max(), d[f["tip"]].mean()

    def opening():
        return sum(robot.model.joint_positions[n]
                   + trusty.affine.joint_position(world, robot.joints[n])
                   for n in franka.FINGER_JOINTS)

    def step():
        T, width = trajectory.step(args.dt)
        phase = trajectory.name
        state["t"] = state["t"] + args.dt if phase == state["phase"] else args.dt
        state["phase"] = phase
        controller.command(T)
        if phase in ("squeeze", "settle_grip", "lift", "carry", "hold"):
            ramp = min_jerk(state["t"] / SQUEEZE_TIME) if phase == "squeeze" else 1.0
            force = args.force * ramp
            width = opening() - 2.0 * force / franka.FINGER_STIFFNESS
        for name in franka.FINGER_JOINTS:
            trusty.actuators.set_joint_target(world, robot.actuators[name],
                                              0.5 * width - robot.model.joint_positions[name])
        t0 = time.perf_counter()
        world.step()
        stats["wall"] += time.perf_counter() - t0
        controller.observe()
        report = world.last_report()
        stats["steps"] += 1
        stats["iters"] = max(stats["iters"], report.iterations)
        stats["unconverged"] += not report.converged

        if phase in ("lift", "carry", "hold"):
            Th = controller.pose()
            c = Th[:3, :3].T @ (ball_center() - Th[:3, 3])
            state["held"] = c if state["held"] is None else state["held"]
            stats["slip"] = max(stats["slip"], float(np.linalg.norm(c - state["held"])))
            stats["lift"] = max(stats["lift"], float(ball_center()[2] - center[2]))

    def meshes():
        out = common.meshes(world, robot)
        out += [(f"finray{i}", positions(f), f["faces"], (0.95, 0.55, 0.20))
                for i, f in enumerate(fingers)]
        V = trusty.affine.surface_positions(world, ball)
        _, F = trusty.surface.mesh(world, ball)
        return out + [("ball", np.asarray(V), np.asarray(F), (0.25, 0.55, 0.85))]

    def setup_scene(ps):
        V = np.array([[0.1, -0.35, TABLE_Z], [0.8, -0.35, TABLE_Z],
                      [0.8, 0.35, TABLE_Z], [0.1, 0.35, TABLE_Z]])
        ps.register_surface_mesh("table", V, np.array([[0, 1, 2], [0, 2, 3]]),
                                 color=(0.55, 0.45, 0.35))

    print(f"Fin Ray: {len(rest[0])} nodes, {MODES} modes plus a floating frame per finger; "
          f"grip {args.force:.1f} N per finger")
    common.run(args, step=step, meshes=meshes,
               gui_text=lambda: [f"phase {trajectory.name}",
                                 "flank / tip out {:.2f} / {:.2f} mm".format(
                                     *(1e3 * np.array(flank_out(0))))],
               camera=((0.75, -0.40, 0.25), (0.45, 0.0, 0.08)), setup_scene=setup_scene)
    for i in range(len(fingers)):
        dent, tip = flank_out(i)
        print(f"Fin Ray {i}: front flank pushed out up to {1e3 * dent:.2f} mm, its tip "
              f"{1e3 * tip:.2f} mm")
    print(f"ball lifted {1e2 * stats['lift']:.2f} cm, "
          f"slipped {1e3 * stats['slip']:.2f} mm in the grip")
    print(f"{stats['steps']} steps, {1e3 * stats['wall'] / max(stats['steps'], 1):.2f} ms/step, "
          f"newton max {stats['iters']}, unconverged {stats['unconverged']}")


if __name__ == "__main__":
    main()
