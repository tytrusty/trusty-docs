"""A lumbar spine bent by a pure moment: how far L1 rotates against L5.

Source: Finley SM, Brodke DS, Spina NT, DeDen CA, Ellis BJ (2018), "FEBio finite element models of the human
lumbar spine", Computer Methods in Biomechanics and Biomedical Engineering, doi:10.1080/10255842.2018.1478967,
and its model in the FEBio model repository, project 57, https://repo.febio.org/permalink/project/57 (the 49-year-old
female L1-L5 quadratic tetrahedral mesh, used as published; see data/README.md).

L5 is held fixed and a pure moment on L1 ramps to 7.5 N*m, in flexion or extension
(`--direction both` runs both in turn). The script prints L1's rotation after every load
step, next to the paper's Figure 3A value. `--order quadratic` is the published, validated
element order; the default linear tetrahedra run about 15 times faster.

Usage:
    python examples/biomechanics/lumbar_spine.py                                # live polyscope
    python examples/biomechanics/lumbar_spine.py --no-viewer                    # print the rotation, flexion
    python examples/biomechanics/lumbar_spine.py --no-viewer --direction extension --order quadratic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "lumbar_spine.npz"
DENSITY = 1000.0                                   # kg/m^3; the equilibrium does not depend on it
ANNULUS = dict(k1=0.296e6, k2=65.0, kappa=0.0)     # fiber stiffness (Pa), stiffening rate, and no fiber dispersion
RIGID_STIFFNESS = 1e9                              # Pa: large enough that the driven endplate turns as one piece
CONTACT_DHAT = 2e-5                                # m, how close two surfaces get before contact pushes them apart
ORDERS = {"linear": trusty.fem.ElementOrder.Linear, "quadratic": trusty.fem.ElementOrder.Quadratic}
PAPER_FIG_3A = {"flexion": 19.8, "extension": -15.5}   # degrees at 7.5 N*m, read from the plot (about 1 degree)
PART_COLORS = {"cortical bone": (0.85, 0.85, 0.80), "posterior bone": (0.70, 0.85, 0.70), "trabecular bone": (0.65, 0.70, 0.80),
               "vertebral endplate": (0.30, 0.45, 0.80), "cartilage endplate": (0.55, 0.40, 0.70),
               "facet cartilage": (0.20, 0.70, 0.70), "nucleus": (0.85, 0.30, 0.30), "annulus": (0.93, 0.78, 0.45),
               "fixed endplate": (0.30, 0.45, 0.80), "driven endplate": (0.30, 0.45, 0.80)}
TET_EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
TET_FACES = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]       # outward for a tetrahedron of positive volume


def part_index(data, name):
    return list(data["part_names"]).index(name)


def element_materials(data):
    part = data["element_part"].astype(int)
    fibers = [fiber.astype(float) for fiber in data["annulus_fibers"]]        # two directions per annulus element
    materials = []
    for name, youngs_modulus, poisson_ratio in zip(data["part_names"], data["part_youngs_modulus"], data["part_poisson_ratio"]):
        if name == "annulus":
            materials.append(trusty.HolzapfelGasserOgden(youngs_modulus=youngs_modulus, poisson_ratio=poisson_ratio,
                                                         fiber_directions=fibers, **ANNULUS))
        else:
            materials.append(trusty.NeohookeanBW(youngs_modulus=youngs_modulus, poisson_ratio=poisson_ratio))
    return trusty.fem.ElementMaterials(part, materials)


def part_nodes(data, node_index, name):
    """The body's nodes of one part: its tetrahedra's corners and, for a quadratic body, their edge midpoints.

    `node_index` maps a rest position to the node there."""
    vertices = data["vertices"].astype(float)
    tets = data["tets"][data["element_part"] == part_index(data, name)]
    edges = np.unique(np.sort(tets[:, TET_EDGES].reshape(-1, 2), axis=1), axis=0)
    points = np.concatenate([vertices[np.unique(tets)], 0.5 * (vertices[edges[:, 0]] + vertices[edges[:, 1]])])
    return np.array([node_index[tuple(p)] for p in points if tuple(p) in node_index])


def boundary_triangles(tets):
    """The outward triangles of the tetrahedra's outer surface."""
    faces = tets[:, TET_FACES].reshape(-1, 3)
    _, inverse, count = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    return faces[count[inverse.ravel()] == 1]


def build_world(data, backend: str = "auto", order: str = "linear"):
    world = trusty.World(backend=backend, time_stepping="static", gravity=(0.0, 0.0, 0.0),
                         newton=trusty.NewtonConfig(max_iters=200, tolerance=1e-5))
    vertices, tets = data["vertices"].astype(float), data["tets"]
    body = trusty.fem.add_tet_solid(world, trusty.make_tet_mesh(vertices, tets), element_materials(data), density=DENSITY,
                                    order=ORDERS[order])
    rest = np.asarray(trusty.fem.positions(world, body))
    node_index = {tuple(p): i for i, p in enumerate(rest)}

    # L5 is fixed; L1's endplate follows a rigid body, which the moment turns.
    trusty.constraints.add_pin(world, body, part_nodes(data, node_index, "fixed endplate").tolist())
    driven = part_nodes(data, node_index, "driven endplate")
    surface = boundary_triangles(data["tets"][data["element_part"] == part_index(data, "driven endplate")])
    used, local = np.unique(surface, return_inverse=True)
    rigid = trusty.affine.add_affine_body(world, vertices[used], local.reshape(-1, 3).astype(np.int32),
                                          density=DENSITY, stiffness=RIGID_STIFFNESS)
    trusty.constraints.add_pin(world, body, driven.tolist(), to=rigid)
    on_surface = np.unique(trusty.surface.mesh(world, body)[1])
    couple_nodes = np.intersect1d(on_surface, driven)
    couple = trusty.loads.add_point_load(world, body, couple_nodes.tolist(), np.zeros((len(couple_nodes), 3)))

    # Each ligament is a cable between two points, slack at the rest pose.
    for ends, ligament in zip(data["ligament_ends"].astype(float), data["ligament_set"]):
        rest_length = np.linalg.norm(ends[0] - ends[1])
        rate = data["ligament_rate"][ligament] * rest_length       # exponent of the strain
        stiffness = data["ligament_force"][ligament] * rate         # slope at zero strain (N)
        law = trusty.actuators.ExponentialCable(axial_stiffness=stiffness, exponent=rate)
        trusty.actuators.add_cable(world, body, ends, trusty.actuators.LengthDrive(law=law))

    trusty.contact.enable(world, trusty.contact.Config(dhat=CONTACT_DHAT))
    return world, body, couple, couple_nodes, driven


def couple_forces(positions, moment):
    """Forces on `positions` that sum to zero and turn them by `moment` (N*m, a 3-vector) about their centroid."""
    r = positions - positions.mean(axis=0)
    inertia = np.sum(r * r) * np.eye(3) - r.T @ r
    return np.cross(np.linalg.solve(inertia, moment), r)


def rotation_about_x(rest, positions):
    """Degrees about x of the rotation that best carries `rest` onto `positions` (a Kabsch fit)."""
    u, _, vt = np.linalg.svd((rest - rest.mean(axis=0)).T @ (positions - positions.mean(axis=0)))
    r = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return float(np.degrees(np.arctan2(r[2, 1], r[1, 1])))


def moment_schedule(direction, moment, steps):
    """The moment (N*m) at each load step, `steps` per ramp: up to the full moment, or for `both` up and down each way."""
    up = np.linspace(0.0, moment, steps + 1)[1:]
    if direction == "both":
        return np.concatenate([up, up[::-1][1:], [0.0], -up, -up[::-1][1:], [0.0]])
    return up if direction == "flexion" else -up


class MomentRamp:
    """Applies a schedule of moments on L1 a step at a time and reads its rotation."""

    def __init__(self, world, body, couple, couple_nodes, driven, moments):
        self.world, self.body, self.couple, self.couple_nodes, self.driven = world, body, couple, couple_nodes, driven
        self.moments, self.done = moments, 0
        self.rest = np.asarray(trusty.fem.positions(world, body)).copy()

    def moment_now(self):
        return self.moments[self.done - 1] if self.done else 0.0

    def step(self):
        self.done += 1
        positions = np.asarray(trusty.fem.positions(self.world, self.body))
        # The couple is a dead load: it is re-aimed at the nodes' current positions every step.
        forces = couple_forces(positions[self.couple_nodes], np.array([self.moment_now(), 0.0, 0.0]))
        trusty.loads.set_point_forces(self.world, self.couple, forces)
        self.world.step()
        return self.rotation()

    def rotation(self):
        positions = np.asarray(trusty.fem.positions(self.world, self.body))
        return rotation_about_x(self.rest[self.driven], positions[self.driven])


def run_viewer(data, ramp):
    ps = init_polyscope(headless=False)
    node_index = {tuple(p): i for i, p in enumerate(ramp.rest)}
    colors = np.zeros((len(ramp.rest), 3))
    for name, color in PART_COLORS.items():
        colors[part_nodes(data, node_index, name)] = color
    mesh = ps.register_surface_mesh("spine", ramp.rest, np.asarray(trusty.surface.mesh(ramp.world, ramp.body)[1]))
    mesh.add_color_quantity("part", colors, enabled=True)
    ps.reset_camera_to_home_view()
    state = {"playing": False, "rotation": 0.0}

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and ramp.done < len(ramp.moments):
            state["rotation"] = ramp.step()
            mesh.update_vertex_positions(trusty.fem.positions(ramp.world, ramp.body))
        psim.Text(f"step {ramp.done} / {len(ramp.moments)}   moment {ramp.moment_now():+.2f} N*m   rotation {state['rotation']:+.2f} deg")

    ps.set_user_callback(callback)
    ps.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--direction", choices=["flexion", "extension", "both"], default="flexion",
                    help="bend forward or back, or both in turn")
    ap.add_argument("--moment", type=float, default=7.5, help="the largest moment on L1 (N*m)")
    ap.add_argument("--steps", type=int, default=16, help="load steps from no moment to the full moment (and back, for both)")
    ap.add_argument("--order", choices=list(ORDERS), default="linear", help="tetrahedron order: quadratic is the published one, linear is faster")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true", help="headless: print the rotation after every load step")
    args = ap.parse_args()

    data = dict(np.load(DATA))
    ramp = MomentRamp(*build_world(data, args.backend, args.order), moment_schedule(args.direction, args.moment, args.steps))
    if args.no_viewer:
        for _ in ramp.moments:
            rotation = ramp.step()
            solve = ramp.world.last_report()
            print(f"load step {ramp.done:2d}   moment {ramp.moment_now():+5.2f} N*m   L1 rotation {rotation:+6.2f} deg   "
                  f"Newton {solve.iterations:3d}{'' if solve.converged else '  (not converged)'}", flush=True)
        for direction in ("flexion", "extension") if args.direction == "both" else (args.direction,):
            print(f"paper, Fig. 3A at 7.5 N*m, {direction}: {PAPER_FIG_3A[direction]:+.1f} deg")
        return
    run_viewer(data, ramp)


if __name__ == "__main__":
    main()
