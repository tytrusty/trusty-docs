"""A car's front crash-management system crushed against an angled barrier at 15 km/h.

A curved bumper beam and two crash boxes (quadratic hexes, one element through the wall,
von Mises plasticity) are welded to the front of a near-rigid vehicle body. The vehicle
drives into a fixed rigid barrier that covers 40% of its width and is turned 10 degrees,
as in the RCAR low-speed structural test, so one crash box takes the blow and folds up.

The crash boxes are DP600 dual-phase steel and the beam is press-hardened 22MnB5. The
struck box's crush force is compared with the superfolding estimate of Wierzbicki and
Abramowicz, "On the crushing mechanics of thin-walled structures", J. Appl. Mech. 50 (1983)
727-734, doi:10.1115/1.3167137.

Usage:
    python examples/fem/bumper_crash.py              # live polyscope
    python examples/fem/bumper_crash.py --no-viewer  # print the crash results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope   # noqa: E402


E, NU   = 200.0e9, 0.30            # steel
DENSITY = 7850.0                   # kg/m^3

# Crash boxes: DP600 (yield 330-430 MPa, tensile strength 590-700 MPa, A80 >= 20% in the
# Tata Steel datasheet). The hardening slope runs a straight line from the yield stress to the
# true stress at uniform elongation of a measured DP600 (Shetty and Nilsson 2016, Table 1:
# Rp0.2 377 MPa, Rm 632 MPa, Ag 17.3%).
BOX_YIELD     = 380.0e6            # Pa
BOX_HARDENING = 2.3e9              # Pa, isotropic
# Bumper beam: press-hardened 22MnB5 (yield about 1100 MPa, tensile strength about 1500 MPa at
# 5-7% uniform elongation).
BEAM_YIELD     = 1100.0e6          # Pa
BEAM_HARDENING = 8.0e9             # Pa, isotropic

BOX_W, BOX_H   = 0.090, 0.070      # m, outside section: width (y) and height (z)
BOX_LENGTH     = 0.180             # m, along the box's axis
BOX_WALL       = 1.6e-3            # m
BOX_CELLS      = (18, 14, 45)      # elements across the width, across the height, along the box
BEAD_DEPTH     = 4.0e-3            # m, trigger beads pressed into the wide faces
BEAD_AT        = (0.030, 0.070)    # m behind the box's front end
BEAD_HALF      = 0.012             # m, half-length of a bead along the box
TRACK          = 0.90              # m between the crash boxes

BEAM_LENGTH    = 1.20              # m
BEAM_D, BEAM_H = 0.045, 0.100      # m, outside section: depth (x) and height (z)
BEAM_WALL      = 2.0e-3            # m
BEAM_SWEEP     = 3.0               # m, radius of the arc the beam bends back on
BEAM_CELLS     = (5, 10)           # elements across the depth and the height
BEAM_STATION   = 0.010             # m between the beam's cross-sections along y

CAR_MASS   = 1200.0                # kg
CAR_WIDTH  = 1.80                  # m
RAIL       = (0.10, 0.08)          # m, section of each frame rail: width (y) and height (z)
REAR_X     = -0.75                 # m, rear of the frame rails and cross-member
CROSS_X    = -0.65                 # m, front of the cross-member
CAR_STIFFNESS = 10.0 * E           # Pa: ten times steel's modulus, so the body is rigid

OVERLAP = 0.40                     # fraction of the car's width the barrier covers
ANGLE   = np.radians(10.0)         # barrier face, turned from square on
GAP     = 0.005                    # m between the beam and the barrier at the start

DHAT = 2.0e-4                      # m, contact distance
KAPPA = 1.0e8                      # Pa, contact stiffness: steel must not squeeze through the gap
MU   = 0.2
DT   = 1.0e-4                      # s


class Scene(NamedTuple):
    world: object
    beam: int
    boxes: list[int]
    car: int
    car_rest: np.ndarray           # (n, 3) rest vertices of the car
    car_points: tuple[np.ndarray, np.ndarray]   # rest points filling the car, their masses
    wall: tuple[np.ndarray, np.ndarray]
    rings: list[tuple[np.ndarray, np.ndarray]]   # per box: its front and rear nodes


def ring(width: float, height: float, nw: int, nh: int, inset: float) -> np.ndarray:
    """(a, b) nodes round a width x height rectangle centred on the origin, counter-clockwise
    from its lower-left corner, evenly spaced and then moved in by `inset`."""
    w, h = width / 2.0, height / 2.0
    a = np.r_[np.linspace(-w, w, nw, endpoint=False), np.full(nh, w),
              np.linspace(w, -w, nw, endpoint=False), np.full(nh, -w)]
    b = np.r_[np.full(nw, -h), np.linspace(-h, h, nh, endpoint=False),
              np.full(nw, h), np.linspace(h, -h, nh, endpoint=False)]
    return np.c_[np.clip(a, -(w - inset), w - inset), np.clip(b, -(h - inset), h - inset)]


def tube_hexes(ni: int, nk: int) -> np.ndarray:
    """Hexes of a tube one element thick, for nodes numbered (i * 2 + j) * (nk + 1) + k with i
    around the section (periodic), j through the wall and k along the tube."""
    i, k = (v.ravel() for v in np.meshgrid(np.arange(ni), np.arange(nk), indexing="ij"))
    n = lambda i, j, k: ((i % ni) * 2 + j) * (nk + 1) + k
    return np.stack([n(i, 0, k), n(i + 1, 0, k), n(i + 1, 1, k), n(i, 1, k),
                     n(i, 0, k + 1), n(i + 1, 0, k + 1), n(i + 1, 1, k + 1), n(i, 1, k + 1)],
                    axis=1)


def beam_stations() -> tuple[np.ndarray, np.ndarray]:
    """(y, x) along the beam's rear face, one point per cross-section."""
    y = BEAM_STATION * np.arange(-round(BEAM_LENGTH / BEAM_STATION / 2),
                                 round(BEAM_LENGTH / BEAM_STATION / 2) + 1)
    return y, -BEAM_SWEEP * (1.0 - np.sqrt(1.0 - (y / BEAM_SWEEP) ** 2))


def beam_mesh() -> trusty.HexMesh:
    """The bumper beam: a closed rectangular tube bent back on an arc, its rear face at x = 0
    in the middle."""
    y_station, _ = beam_stations()
    angle = np.arcsin(y_station / BEAM_SWEEP)
    nd, nh = BEAM_CELLS
    P = np.zeros((2 * (nd + nh), 2, len(angle), 3))
    for j, inset in enumerate((BEAM_WALL, 0.0)):             # inner wall surface, then outer
        a, b = ring(BEAM_D, BEAM_H, nd, nh, inset).T
        depth = a + BEAM_D / 2.0                             # forward from the rear face
        r = BEAM_SWEEP + depth[:, None]
        P[:, j, :, 0] = -BEAM_SWEEP + r * np.cos(angle)
        P[:, j, :, 1] = r * np.sin(angle)
        P[:, j, :, 2] = b[:, None]
    return trusty.make_hex_mesh(P.reshape(-1, 3), tube_hexes(len(P), len(angle) - 1))


def box_mesh(y0: float, beam_x) -> trusty.HexMesh:
    """A crash box centred on y = y0 whose front end lies on the beam's slanted rear face,
    `beam_x(y)` its x, and whose rear end is flat, `BOX_LENGTH` behind the face on its axis.
    Two beads on the wide faces are pressed in to start the first fold."""
    nw, nh, nk = BOX_CELLS
    rear = beam_x(y0) - BOX_LENGTH
    a_out, b_out = ring(BOX_W, BOX_H, nw, nh, 0.0).T
    wide = np.abs(b_out) == BOX_H / 2.0                      # nodes on the wide faces
    across = np.clip(np.cos(np.pi * a_out / BOX_W), 0.0, 1.0)
    P = np.zeros((2 * (nw + nh), 2, nk + 1, 3))
    for j, inset in enumerate((0.0, BOX_WALL)):              # outer wall surface, then inner
        a, b = ring(BOX_W, BOX_H, nw, nh, inset).T
        front = beam_x(y0 + a)
        for k in range(nk + 1):
            s = k / nk
            behind = (1.0 - s) * (front - rear)              # distance behind the front end
            bead = sum(np.cos(np.pi / 2.0 * np.clip((behind - at) / BEAD_HALF, -1.0, 1.0)) ** 2
                       for at in BEAD_AT)
            P[:, j, k, 0] = rear + s * (front - rear)
            P[:, j, k, 1] = y0 + a
            P[:, j, k, 2] = b - np.sign(b) * BEAD_DEPTH * bead * across * wide
    return trusty.make_hex_mesh(P.reshape(-1, 3), tube_hexes(len(P), nk))


def car_surface(rail_front: float) -> tuple[np.ndarray, np.ndarray]:
    """A closed triangle surface for the vehicle: two frame rails reaching forward to
    `rail_front`, joined at the back by a cross-member."""
    y_in, y_out = TRACK / 2.0 - RAIL[0] / 2.0, TRACK / 2.0 + RAIL[0] / 2.0
    outline = np.array([(REAR_X, -y_out), (rail_front, -y_out), (rail_front, -y_in),
                        (CROSS_X, -y_in), (CROSS_X, y_in), (rail_front, y_in),
                        (rail_front, y_out), (REAR_X, y_out)])
    cap = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 7), (7, 4, 5), (7, 5, 6)])
    h, n = RAIL[1] / 2.0, len(outline)
    V = np.r_[np.c_[outline, np.full(n, -h)], np.c_[outline, np.full(n, h)]]
    i = np.arange(n)
    walls = np.r_[np.c_[i, (i + 1) % n, n + (i + 1) % n], np.c_[i, n + (i + 1) % n, n + i]]
    return V, np.r_[cap[:, ::-1], cap + n, walls]


def barrier_surface(beam_V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A block with its face turned `ANGLE` from square on and starting `GAP` ahead of the
    beam's nearest point. It covers `OVERLAP` of the car's width from the struck side."""
    n = np.array([np.cos(ANGLE), np.sin(ANGLE)])             # into the barrier
    t = np.array([-np.sin(ANGLE), np.cos(ANGLE)])            # along the face
    y_edge = CAR_WIDTH * (0.5 - OVERLAP)
    y_end = CAR_WIDTH / 2.0 + 0.1
    offset = (beam_V[:, :2] @ n).max() + GAP
    on_face = lambda y: offset * n + t * (y - offset * n[1]) / t[1]
    face = np.array([on_face(y_edge), on_face(y_end)])
    xy = np.r_[face, face[::-1] + 0.3 * n]
    V = np.r_[np.c_[xy, np.full(4, -0.3)], np.c_[xy, np.full(4, 0.3)]]
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 5, 1], [0, 4, 5],
                  [1, 6, 2], [1, 5, 6], [2, 7, 3], [2, 6, 7], [3, 4, 0], [3, 7, 4]])
    return V, F


def volume(V: np.ndarray, F: np.ndarray) -> float:
    return float(np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) / 6.0)


def car_points(rail_front: float, mass: float) -> tuple[np.ndarray, np.ndarray]:
    """Points filling the vehicle body, and the mass each carries: they carry its momentum
    and kinetic energy through the crash."""
    y_in, y_out = TRACK / 2.0 - RAIL[0] / 2.0, TRACK / 2.0 + RAIL[0] / 2.0
    parts = [((REAR_X, rail_front), (-y_out, -y_in)), ((REAR_X, rail_front), (y_in, y_out)),
             ((REAR_X, CROSS_X), (-y_in, y_in))]
    h = RAIL[1] / 2.0

    def cells(lo, hi):                                       # midpoints of ~1 cm cells
        n = max(1, round((hi - lo) / 0.01))
        return lo + (hi - lo) * (np.arange(n) + 0.5) / n

    points, weights = [], []
    for (x0, x1), (y0, y1) in parts:
        grid = np.stack(np.meshgrid(cells(x0, x1), cells(y0, y1), cells(-h, h), indexing="ij"), -1)
        points.append(grid.reshape(-1, 3))
        weights.append(np.full(len(points[-1]), (x1 - x0) * (y1 - y0) * 2.0 * h / len(points[-1])))
    weights = np.concatenate(weights)
    return np.concatenate(points), mass * weights / weights.sum()


def build_scene(backend: str, speed: float, mass: float) -> Scene:
    world = trusty.World(backend=backend, timestep=DT, time_stepping="bdf2",
                         gravity=(0.0, 0.0, 0.0))      # a few tens of ms: gravity is negligible
    trusty.contact.enable(world, trusty.contact.Config(dhat=DHAT, kappa=KAPPA))
    quadratic = trusty.fem.ElementOrder.QuadraticSerendipity
    dp600 = trusty.HenckyVonMises(youngs_modulus=E, poisson_ratio=NU, yield_stress=BOX_YIELD,
                                  isotropic_hardening=BOX_HARDENING, kinematic_hardening=0.0)
    boron = trusty.HenckyVonMises(youngs_modulus=E, poisson_ratio=NU, yield_stress=BEAM_YIELD,
                                  isotropic_hardening=BEAM_HARDENING, kinematic_hardening=0.0)
    v = np.array([speed / 3.6, 0.0, 0.0])

    y_back, x_back = beam_stations()
    beam_x = lambda y: np.interp(y, y_back, x_back)
    beam_mesh_ = beam_mesh()
    beam = trusty.fem.add_hex_solid(world, beam_mesh_, boron, DENSITY, order=quadratic,
                                    friction_mu=MU)
    box_meshes = [box_mesh(y0, beam_x) for y0 in (-TRACK / 2.0, TRACK / 2.0)]
    boxes = [trusty.fem.add_hex_solid(world, mesh, dp600, DENSITY, order=quadratic,
                                      friction_mu=MU) for mesh in box_meshes]

    rail_front = beam_x(TRACK / 2.0) - BOX_LENGTH
    V, F = car_surface(rail_front)
    car = trusty.affine.add_affine_body(world, V, F, density=mass / volume(V, F),
                                        stiffness=CAR_STIFFNESS, friction_mu=MU)

    # Each box is welded to the beam along its front end and to the car along its rear end.
    rings = []
    for box in boxes:
        rest = np.asarray(trusty.fem.positions(world, box))
        front = np.flatnonzero(np.abs(rest[:, 0] - beam_x(rest[:, 1])) < 1e-8)
        rear = np.flatnonzero(np.abs(rest[:, 0] - rail_front) < 1e-8)
        trusty.constraints.add_pin(world, box, front.tolist(), to=beam)
        trusty.constraints.add_pin(world, box, rear.tolist(), to=car)
        trusty.fem.set_velocity(world, box, np.tile(v, (len(rest), 1)))
        rings.append((front, rear))
    n_beam = len(np.asarray(trusty.fem.positions(world, beam)))
    trusty.fem.set_velocity(world, beam, np.tile(v, (n_beam, 1)))
    trusty.affine.set_velocity(world, car, v)

    wall = barrier_surface(np.asarray(beam_mesh_.vertices))
    trusty.contact.add_wall(world, "barrier", np.asfortranarray(wall[0]),
                            np.asfortranarray(wall[1].astype(np.int32)), friction_mu=MU)
    return Scene(world, beam, boxes, car, V, car_points(rail_front, mass), wall, rings)


def car_motion(s: Scene) -> np.ndarray:
    """The car's current affine map (4, 3): a rest point p goes to [p, 1] @ X."""
    V = np.asarray(trusty.affine.surface_positions(s.world, s.car))
    return np.linalg.lstsq(np.c_[s.car_rest, np.ones(len(V))], V, rcond=None)[0]


def penetration(points: np.ndarray, V: np.ndarray, F: np.ndarray, facing: np.ndarray) -> float:
    """Deepest (m) any of `points` lies behind the faces of the surface (V, F) that look along
    `facing` (within 60 degrees) and stand within 10 cm of the points sideways."""
    normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    near = np.abs(V[F].mean(axis=1)[:, 1] - points[:, 1].mean()) < 0.1
    keep = (normal @ facing > 0.5) & near
    bvh = trusty.contact.MeshBvh(V, F[keep].astype(np.int32))
    sqr_distance, face, closest = bvh.closest_points(points)
    behind = np.einsum("ij,ij->i", points - closest, normal[keep][face]) < 0.0
    return float(np.sqrt(sqr_distance[behind]).max(initial=0.0))


class Run(NamedTuple):
    """What is recorded each step (the first entry is the initial state)."""
    car: list               # the car's affine map
    ring_x: list            # per box: mean x of its front and of its rear nodes
    into_beam: list         # deepest crash-box node inside the beam (m)
    into_car: list          # deepest crash-box node inside the car (m)
    iterations: list        # Newton iterations


def record(s: Scene, run: Run) -> None:
    pos = [np.asarray(trusty.fem.positions(s.world, b)) for b in (s.beam, *s.boxes)]
    boxes = pos[1:]
    beam_V = pos[0]
    _, beam_F = trusty.surface.mesh(s.world, s.beam)
    car_V = np.asarray(trusty.affine.surface_positions(s.world, s.car))
    _, car_F = trusty.surface.mesh(s.world, s.car)
    run.car.append(car_motion(s))
    run.ring_x.append([[P[ring, 0].mean() for ring in rings] for P, rings in zip(boxes, s.rings)])
    run.into_beam.append(max(penetration(P, beam_V, beam_F, np.array([-1.0, 0.0, 0.0])) for P in boxes))
    run.into_car.append(max(penetration(P, car_V, car_F, np.array([1.0, 0.0, 0.0])) for P in boxes))
    run.iterations.append(s.world.last_report().iterations)


def new_run(s: Scene) -> Run:
    run = Run([], [], [], [], [])
    record(s, run)
    run.iterations[0] = 0
    return run


def centre(s: Scene, X: np.ndarray) -> np.ndarray:
    """Where the car's centre of mass is, given its affine map X."""
    points, mass = s.car_points
    return np.r_[mass @ points / mass.sum(), 1.0] @ X


def finished(s: Scene, run: Run) -> bool:
    """The car has stopped and is rolling back off the barrier."""
    return len(run.car) > 20 and centre(s, run.car[-1])[0] <= centre(s, run.car[-2])[0]


def advance(s: Scene, run: Run) -> None:
    s.world.step()
    record(s, run)


def summarise(s: Scene, run: Run, mass: float) -> None:
    """Print the barrier force against crush, the energy balance, the struck box's mean crush
    force against the superfolding estimate, and the deepest overlap of the welded parts."""
    X = np.array(run.car)
    t = np.arange(len(X)) * DT
    points, m = s.car_points
    P1 = np.c_[points, np.ones(len(points))]
    moments = P1.T @ (m[:, None] * P1)                       # sum of m [p, 1]^T [p, 1]
    X_dot = np.gradient(X, DT, axis=0)
    momentum = np.einsum("i,nij->nj", moments[3], X_dot)
    kinetic = 0.5 * np.einsum("nij,ik,nkj->n", X_dot, moments, X_dot)
    # The barrier's force on the front end is the rate at which the car loses momentum. The front
    # end weighs about 11 kg, so the car feels the same force to within its inertia.
    window = round(1.0e-3 / DT)                              # 1 ms moving average
    force = -np.convolve(np.gradient(momentum[:, 0], DT), np.ones(window) / window, "same")
    x = np.array([centre(s, Xn)[0] for Xn in X])
    start = int(np.argmax(momentum[:, 0] < 0.999 * momentum[0, 0]))   # first touch
    crush = x - x[start]
    end = len(X) - 1

    print(f"\n{'step':>5} {'ms':>6} {'crush mm':>9} {'km/h':>6} {'force kN':>9} "
          f"{'car kJ':>7} {'absorbed kJ':>12} {'iters':>6}")
    for n in range(start, end + 1, max(1, (end - start) // 24)):
        print(f"{n:5d} {1e3 * t[n]:6.1f} {1e3 * crush[n]:9.1f} {3.6 * momentum[n, 0] / mass:6.2f} "
              f"{1e-3 * force[n]:9.1f} {1e-3 * kinetic[n]:7.2f} "
              f"{1e-3 * (kinetic[start] - kinetic[n]):12.2f} {run.iterations[n]:6d}")
    peak = int(np.argmax(force))
    print(f"\ncrush to {1e3 * crush.max():.0f} mm in {1e3 * (t[end] - t[start]):.1f} ms; "
          f"peak force {1e-3 * force[peak]:.1f} kN at {1e3 * crush[peak]:.0f} mm crush; "
          f"mean force {1e-3 * (kinetic[start] - kinetic[end]) / crush.max():.1f} kN")
    print(f"vehicle: {1e-3 * kinetic[start]:.2f} kJ at impact, {1e-3 * kinetic[end]:.2f} kJ at the "
          f"end ({1e-3 * (kinetic[start] - kinetic[end]):.2f} kJ taken by the front end and the "
          f"barrier contact), {3.6 * momentum[end, 0] / mass:.2f} km/h")

    # The struck box is the one inside the barrier's overlap (y > 0).
    length = np.array(run.ring_x)[:, :, 0] - np.array(run.ring_x)[:, :, 1]
    stroke = length[0] - length
    k = 1
    last = int(np.argmax(stroke[:, k]))
    work = np.sum(0.5 * (force[start + 1:last + 1] + force[start:last]) * np.diff(stroke[start:last + 1, k]))
    centreline = (BOX_W + BOX_H - 2.0 * BOX_WALL) / 2.0
    estimate = lambda flow: 9.56 * flow * BOX_WALL ** (5.0 / 3.0) * centreline ** (1.0 / 3.0)
    print(f"\nstruck box: crushed {1e3 * stroke[last, k]:.0f} mm of {1e3 * length[0, k]:.0f} mm, "
          f"mean crush force {1e-3 * work / stroke[last, k]:.1f} kN; "
          f"the other box {1e3 * stroke.max(axis=0)[0]:.0f} mm")
    print(f"superfolding estimate, C = {1e3 * centreline:.1f} mm (mean centreline side): "
          f"{1e-3 * estimate(BOX_YIELD):.1f} kN with sigma_0 = yield {1e-6 * BOX_YIELD:.0f} MPa, "
          f"{1e-3 * estimate(BOX_YIELD + 0.5 * BOX_HARDENING * 0.15):.1f} kN with the mean flow "
          f"stress to 15% strain {1e-6 * (BOX_YIELD + 0.5 * BOX_HARDENING * 0.15):.0f} MPa")
    print(f"\ncrash-box nodes inside the beam: up to {1e3 * max(run.into_beam):.3f} mm "
          f"(at the end {1e3 * run.into_beam[-1]:.3f} mm); inside the car: up to "
          f"{1e3 * max(run.into_car):.3f} mm (at the end {1e3 * run.into_car[-1]:.3f} mm)")


def run_headless(s: Scene, steps: int, mass: float) -> None:
    run = new_run(s)
    for i in range(steps):
        advance(s, run)
        if i % 50 == 49:
            print(f"step {i + 1:4d}  {run.iterations[-1]} Newton iterations", flush=True)
        if finished(s, run):
            break
    summarise(s, run, mass)


def run_viewer(s: Scene, steps: int) -> None:
    ps = init_polyscope(headless=False)
    run = new_run(s)
    bodies = {"beam": s.beam, "box 0": s.boxes[0], "box 1": s.boxes[1]}
    meshes = {}
    for name, b in bodies.items():
        _, F = trusty.surface.mesh(s.world, b)
        meshes[name] = ps.register_surface_mesh(
            name, np.asarray(trusty.fem.positions(s.world, b)), F)
    car_V = trusty.affine.surface_positions(s.world, s.car)
    _, car_F = trusty.surface.mesh(s.world, s.car)
    car = ps.register_surface_mesh("car", np.asarray(car_V), np.asarray(car_F), color=(0.25, 0.45, 0.75))
    ps.register_surface_mesh("barrier", *s.wall, color=(0.45, 0.47, 0.50))
    state = {"i": 0, "playing": False}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps and not finished(s, run):
            advance(s, run)
            state["i"] += 1
            for name, b in bodies.items():
                meshes[name].update_vertex_positions(np.asarray(trusty.fem.positions(s.world, b)))
                meshes[name].add_scalar_quantity(
                    "plastic strain", np.asarray(trusty.fem.plastic_strain(s.world, b)),
                    cmap="viridis", vminmax=(0.0, 0.3), enabled=True)
            car.update_vertex_positions(np.asarray(trusty.affine.surface_positions(s.world, s.car)))
        psim.Text(f"step {state['i']} / {steps}")

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speed", type=float, default=15.0, help="impact speed (km/h)")
    ap.add_argument("--mass", type=float, default=CAR_MASS, help="vehicle mass (kg)")
    ap.add_argument("--steps", type=int, default=800,
                    help="most steps to take; the run ends sooner once the car rolls back")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true", help="headless: print the crash results")
    args = ap.parse_args()
    s = build_scene(args.backend, args.speed, args.mass)
    if args.no_viewer:
        run_headless(s, args.steps, args.mass)
    else:
        run_viewer(s, args.steps)


if __name__ == "__main__":
    main()
