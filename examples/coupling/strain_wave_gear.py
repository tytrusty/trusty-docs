"""A strain-wave (harmonic drive) gear lifting a weight: a flexible cup, an elliptical cam and a fixed ring.

A thin steel cup (the flexspline) carries external teeth at its open end. An
elliptical cam (the wave generator) is pushed into it, which spreads the cup
into an ellipse and presses its teeth into the internal teeth of a fixed ring
(the circular spline) at the two ends of the long axis. Turning the cam then
carries those two meshing zones around the ring; because the ring has two
more teeth than the cup, each cam revolution turns the cup back by two teeth.
The cup is the output, with a reduction of -teeth / 2 (30:1 for 60 teeth).

The gear lies on its side, like a robot joint, with a steel rod bolted to its
output and a cast-iron weight plate hanging from a hook at the rod's end.
A brake holds the output while the cam slides in, then lets go, and the motor
turning the cam lifts the weight a thirtieth as fast. The plate is hung pulled
aside and let go, so it swings on its hook as it rises.

The cup is a reduced-order body: a floating frame that carries its turn
plus a few of its vibration modes in that frame, which describe the
rotating elliptical wave and the cup's flexing. The cam, the ring and the
output flange, rod and weight are near-rigid affine bodies, and all of the meshing is
intersection-free contact. Meshes are generated in the script.

Usage:
    python examples/coupling/strain_wave_gear.py
    python examples/coupling/strain_wave_gear.py --no-viewer
    python examples/coupling/strain_wave_gear.py --weight 10 --no-viewer
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope   # noqa: E402

TEETH          = 60       # teeth of the cup; the ring has two more
TOOTH_CELLS    = 6        # mesh cells around each tooth
MODULE         = 0.5e-3   # tooth size (m)
PRESSURE_ANGLE = np.radians(20.0)
YOUNGS         = 2.0e11   # steel (Pa)
POISSON        = 0.3
DENSITY        = 7850.0   # kg/m^3
CAM_CLEARANCE  = 0.02e-3  # radial gap between the cam and the cup's bore at the long axis (m)
CAM_FACETS     = 1440     # facets around the cam: much finer than the bore's, or the cam cogs over them

CONTACT_DHAT   = 1e-5     # contact gap (m): well below the 50 um tooth clearance and the cam clearance
CONTACT_KAPPA  = 1e8      # contact stiffness (Pa); softer lets the steel surfaces squeeze through the gap
RIGID          = 1e10     # near-rigid body and joint stiffness (Pa)
HUB_PIN        = 1e8      # stiffness of each hub node's pin to the output flange (N/m)
SLIDE_DRIVE    = 1e8      # cam push-in drive (N/m)
TURN_DRIVE     = 1e4      # cam turn drive (N*m/rad)
START_GAP      = 2e-4     # cam starts this far above the cup's open end (m)
TIMESTEP       = 1 / 480  # s; at 1 degree per step the cam turns at 80 rpm
GRAVITY        = 9.80665  # m/s^2, along -y: the gear's axis is horizontal
HUB_PIN_SPOKES = 12       # places round the hub pinned to the flange; the modes hold the hub, so a few fix it
ARM_LENGTH     = 0.2      # from the gear's axis to the hook (m)
ROD_SIDE       = 0.01     # the steel rod's square section (m)
PLATE_THICK    = 0.022    # the weight plate's thickness (m); its radius follows from its mass
PLATE_HOLE     = 0.013    # radius of its centre hole, which hangs on the hook (m)
IRON_DENSITY   = 7200.0   # cast iron, kg/m^3
PLATE_SWING    = np.radians(5.0)   # the plate is let go this far from hanging straight down
BRAKE          = 1e4      # output brake held while the cam slides in (N*m/rad)
RING_FILE      = Path(__file__).resolve().parent.parent / "data" / "strain_wave_gear_ring.npz"


# ----------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------

def involute(angle):
    return np.tan(angle) - angle


def tooth_outline(teeth, r_low, r_high, num_samples):
    """One pitch of an involute external gear outline centred on a tooth, as `num_samples`
    (angle, radius) points spaced evenly in arc length."""
    r_pitch = teeth * MODULE / 2
    r_base = r_pitch * np.cos(PRESSURE_ANGLE)

    def half_width(r):
        return (np.pi / (2 * teeth) + involute(PRESSURE_ANGLE)
                - involute(np.arccos(np.clip(r_base / r, -1, 1))))

    radii = np.linspace(r_low, r_high, 40)
    flank = [(-half_width(r), r) for r in radii] + [(half_width(r), r) for r in radii[::-1]]
    corners = np.array([(-np.pi / teeth, r_low)] + flank + [(np.pi / teeth, r_low)])
    xy = np.c_[corners[:, 1] * np.cos(corners[:, 0]), corners[:, 1] * np.sin(corners[:, 0])]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = np.linspace(0, arc[-1], num_samples + 1)[:-1]
    x, y = np.interp(s, arc, xy[:, 0]), np.interp(s, arc, xy[:, 1])
    return np.arctan2(y, x), np.hypot(x, y)


def gear_outline(teeth, r_low, r_high, samples_per_tooth):
    """The full outline: `teeth * samples_per_tooth` (angle, radius) points, with a
    tooth centred on the +x axis."""
    angle, radius = tooth_outline(teeth, r_low, r_high, samples_per_tooth)
    angle = (angle[None, :] + 2 * np.pi * np.arange(teeth)[:, None] / teeth).ravel()
    return angle, np.tile(radius, teeth)


def hex_grid(num_i, num_j, num_k):
    """Hexes of a node grid indexed (i, j, k), flattened as `(i (nj+1) + j)(nk+1) + k`,
    periodic in i, in the node order of `trusty.make_beam_hex_mesh`."""
    node = lambda i, j, k: ((i % num_i) * (num_j + 1) + j) * (num_k + 1) + k
    return np.array([[node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k),
                      node(i, j, k + 1), node(i + 1, j, k + 1), node(i + 1, j + 1, k + 1),
                      node(i, j + 1, k + 1)]
                     for i in range(num_i) for j in range(num_j) for k in range(num_k)],
                    dtype=np.int32)


def boundary_quads(hexes):
    """Outward faces of the hexes that belong to one hex only."""
    local = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    faces = hexes[:, local].reshape(-1, 4)
    _, inverse, count = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True,
                                  return_counts=True)
    return faces[count[inverse.ravel()] == 1]


def zip_loops(inner, outer):
    """Triangles joining two closed loops round the z axis, each given by its angles in order
    (counter-clockwise), `inner` indexed first and `outer` after it, facing +z."""
    a, b = np.unwrap(inner), np.unwrap(outer)
    start = int(np.argmin(np.abs((b - a[0] + np.pi) % (2 * np.pi) - np.pi)))
    b = np.unwrap(np.roll(outer, -start))
    b += 2 * np.pi * np.round((a[0] - b[0]) / (2 * np.pi))
    na, nb = len(a), len(b)
    tris, i, j = [], 0, 0
    while i < na or j < nb:
        next_a = a[i + 1] if i + 1 < na else a[0] + 2 * np.pi
        next_b = b[j + 1] if j + 1 < nb else b[0] + 2 * np.pi
        ia, ja = i % na, na + (j + start) % nb
        if j >= nb or (i < na and next_a <= next_b):
            tris.append((ia, ja, (i + 1) % na))
            i += 1
        else:
            tris.append((ia, ja, na + (j + 1 + start) % nb))
            j += 1
    return np.array(tris)


def ring_surface(angle, r_inner, r_outer, z_low, z_high, outer_samples=360):
    """Closed triangle surface of a ring between a star-shaped inner outline and a circle of
    radius `r_outer`, sampled coarsely since only the inner outline can touch anything."""
    n, m = len(angle), outer_samples
    phi = np.linspace(-np.pi, np.pi, m, endpoint=False)
    c, s = np.cos(angle), np.sin(angle)
    V = np.r_[np.c_[r_inner * c, r_inner * s, np.full(n, z_low)],
              np.c_[r_inner * c, r_inner * s, np.full(n, z_high)],
              np.c_[r_outer * np.cos(phi), r_outer * np.sin(phi), np.full(m, z_low)],
              np.c_[r_outer * np.cos(phi), r_outer * np.sin(phi), np.full(m, z_high)]]
    i, j = np.arange(n), (np.arange(n) + 1) % n
    k, l = np.arange(m), (np.arange(m) + 1) % m
    a0, a1, b0, b1 = 0, n, 2 * n, 2 * n + m
    zipped = zip_loops(angle, phi)                       # inner then outer, facing +z
    lift = lambda inner, outer: np.where(zipped < n, zipped + inner, zipped - n + outer)
    F = np.r_[np.c_[a0 + i, a1 + i, a1 + j], np.c_[a0 + i, a1 + j, a0 + j],      # bore
              np.c_[b0 + k, b0 + l, b1 + l], np.c_[b0 + k, b1 + l, b1 + k],      # outside
              lift(a1, b1),                                                     # top
              lift(a0, b0)[:, ::-1]]                                            # bottom
    return V, F.astype(np.int32)


def swept_disc_surface(angle, sections, r_hole, hole_samples=48):
    """Closed triangle surface of a disc with a round hole, swept through `sections`, a
    list of (z, radius(angle)) rings from bottom to top; the hole is sampled coarsely."""
    n, m = len(angle), hole_samples
    c, s = np.cos(angle), np.sin(angle)
    phi = np.linspace(-np.pi, np.pi, m, endpoint=False)
    V = [np.c_[r * c, r * s, np.full(n, z)] for z, r in sections]
    V += [np.c_[r_hole * np.cos(phi), r_hole * np.sin(phi), np.full(m, sections[k][0])] for k in (-1, 0)]
    V = np.vstack(V)
    i, j = np.arange(n), (np.arange(n) + 1) % n
    k, l = np.arange(m), (np.arange(m) + 1) % m
    num = len(sections)
    F = []
    for q in range(num - 1):
        a, b = q * n, (q + 1) * n
        F += [np.c_[a + i, a + j, b + j], np.c_[a + i, b + j, b + i]]
    top, bottom, hole_top, hole_bottom = (num - 1) * n, 0, num * n, num * n + m
    zipped = zip_loops(phi, angle)                       # hole then rim, facing +z
    lift = lambda hole, rim: np.where(zipped < m, zipped + hole, zipped - m + rim)
    F += [lift(hole_top, top), lift(hole_bottom, bottom)[:, ::-1]]
    F += [np.c_[hole_top + k, hole_top + l, hole_bottom + l],
          np.c_[hole_top + k, hole_bottom + l, hole_bottom + k]]
    return V, np.vstack(F).astype(np.int32)


class Gear:
    """Dimensions and meshes of the three parts. The cup's open end is at z = 0 and its
    diaphragm below it; the cam and ring surround the toothed band z in [-face, 0]."""

    def __init__(self):
        self.teeth, self.ring_teeth = TEETH, TEETH + 2
        # Short teeth, so the round cup clears the ring, with the standard 0.25 module bottom
        # clearance, which the cup's open end needs once its coning flares it past the wave.
        self.addendum, self.dedendum = 0.45 * MODULE, 0.70 * MODULE
        self.chamfer = 1.5 * MODULE                                      # the cam's lead-in
        self.pitch_radius = TEETH * MODULE / 2
        self.ring_pitch_radius = self.ring_teeth * MODULE / 2
        self.wave = MODULE                                               # radial amplitude of the ellipse
        self.rim = 1.2 * MODULE                                          # rim under the tooth roots
        self.bore = self.pitch_radius - self.dedendum - self.rim
        self.wall = MODULE                                               # wall thickness
        self.face = 0.16 * 2 * self.pitch_radius                         # tooth band width
        self.length = 0.8 * 2 * self.pitch_radius                        # open end to diaphragm
        self.hub_radius = 0.35 * self.bore
        self.reduction = -TEETH / (self.ring_teeth - TEETH)              # cam turns per output turn

    def flexspline(self):
        """The cup: toothed band, a taper to the thin wall, a fillet, then the diaphragm down
        to the hub. Two elements through the wall. Returns (mesh, hub node ids)."""
        h = 2.5 * MODULE                                                 # target cell height along the profile
        angle, tooth_radius = gear_outline(self.teeth, self.pitch_radius - self.dedendum,
                                           self.pitch_radius + self.addendum,
                                           TOOTH_CELLS)
        n = len(angle)
        fillet = 3 * self.wall
        taper = 12 * MODULE
        stations = [("tooth", z) for z in np.linspace(0, -self.face, max(2, round(self.face / h)) + 1)]
        stations += [("taper", z) for z in np.linspace(-self.face, -self.face - taper, 4)[1:]]
        z_fillet = -self.length + fillet
        wall_end = max(2, round((z_fillet + self.face + taper) / (2 * h)))
        stations += [("wall", z) for z in np.linspace(-self.face - taper, z_fillet, wall_end + 1)[1:]]
        stations += [("fillet", a) for a in np.linspace(0, np.pi / 2, 5)[1:]]
        r_diaphragm = self.bore - fillet
        stations += [("diaphragm", r) for r in np.linspace(
            r_diaphragm, self.hub_radius, max(2, round((r_diaphragm - self.hub_radius) / (2 * h))) + 1)[1:]]
        num_j, num_k = 2, len(stations) - 1
        P = np.zeros((n, num_j + 1, num_k + 1, 3))
        for k, (kind, q) in enumerate(stations):
            for j in range(num_j + 1):
                f = j / num_j
                if kind == "tooth":
                    r, z = self.bore + f * (tooth_radius - self.bore), np.full(n, q)
                elif kind == "taper":
                    w = (q + self.face) / -taper
                    r_out = (1 - w) * (self.pitch_radius - self.dedendum) + w * (self.bore + self.wall)
                    r, z = np.full(n, self.bore + f * (r_out - self.bore)), np.full(n, q)
                elif kind == "wall":
                    r, z = np.full(n, self.bore + f * self.wall), np.full(n, q)
                elif kind == "fillet":
                    rr = fillet + (f - 0.5) * self.wall + self.wall / 2
                    r = np.full(n, self.bore - fillet + rr * np.cos(q))
                    z = np.full(n, z_fillet - rr * np.sin(q))
                else:
                    r, z = np.full(n, q), np.full(n, z_fillet - fillet - f * self.wall)
                P[:, j, k] = np.c_[r * np.cos(angle), r * np.sin(angle), z]
        mesh = trusty.make_hex_mesh(P.reshape(-1, 3), hex_grid(n, num_j, num_k))
        hub = (np.arange(n)[:, None, None] * (num_j + 1) + np.arange(num_j + 1)[None, :, None]) \
            * (num_k + 1) + num_k
        return mesh, hub.ravel()

    def contact_surface(self, mesh):
        """The part of the cup's boundary that can touch anything: the teeth's outer surface
        and the bore under them. (V, F) over the mesh's nodes there."""
        quads = boundary_quads(np.asarray(mesh.elements))
        X = np.asarray(mesh.vertices)
        centre = X[quads].mean(axis=1)
        r, band = np.hypot(centre[:, 0], centre[:, 1]), centre[:, 2] > -self.face - 1e-9
        keep = quads[band & ((r > self.bore + self.rim / 2) | (r < self.bore + 0.1 * MODULE))]
        nodes, local = np.unique(keep.ravel(), return_inverse=True)
        local = local.reshape(keep.shape)
        return X[nodes], np.r_[local[:, [0, 1, 2]], local[:, [0, 2, 3]]].astype(np.int32)

    def circular_spline(self):
        """The ring with internal teeth, shaped to clear the cup's teeth as they run, its tooth
        spaces centred on the cup's long axis."""
        cut = np.load(RING_FILE)
        angle = (cut["angle"][None, :] + 2 * np.pi * np.arange(self.ring_teeth)[:, None] / self.ring_teeth).ravel()
        radius = np.tile(cut["radius"], self.ring_teeth)
        outer = self.ring_pitch_radius + 6 * MODULE * 2.5
        return ring_surface(angle, radius, outer, -self.face, 0.0)

    def wave_generator(self):
        """The cam, centred on the axis with its bottom at z = 0: a bore-radius ellipse
        `bore - clearance + wave cos(2 phi)` with a chamfer on the end that enters the cup first."""
        phi = np.linspace(0, 2 * np.pi, CAM_FACETS + 1)[:-1]
        profile = self.bore - CAM_CLEARANCE + self.wave * np.cos(2 * phi)
        lead_in = self.bore - CAM_CLEARANCE - self.wave - 0.2 * MODULE
        sections = [(0.0, np.minimum(profile, lead_in)), (self.chamfer, profile), (self.face, profile)]
        return swept_disc_surface(phi, sections, 0.3 * self.bore)

    def output_flange(self):
        """A thin disc filling the hub's bore, which the hub is pinned to."""
        phi = np.linspace(0, 2 * np.pi, 49)[:-1]
        r, z = self.hub_radius, -self.length - self.wall / 2
        return swept_disc_surface(phi, [(z - self.wall / 2, np.full(48, r)),
                                        (z + self.wall / 2, np.full(48, r))], 0.1 * r)


# ----------------------------------------------------------------------
# World
# ----------------------------------------------------------------------

def cup_basis(mesh, hub, modes: int):
    """The cup's `modes` lowest vibration modes with its hub held, which the cup carries in its own frame."""
    from trusty.subspace.precompute import build_basis
    material = trusty.StableNeoHookean(youngs_modulus=YOUNGS, poisson_ratio=POISSON)
    world = trusty.World()
    body = trusty.fem.add_hex_solid(world, mesh, material, density=DENSITY)
    # The hub is bolted to the output flange, so the cup bends about a held hub; modes of a free
    # cup all move the hub and the stiff hub pin would make each of them far too stiff.
    trusty.constraints.add_pin(world, body, hub.tolist())
    hub_held = build_basis.build_eigenmodes(world=world, r_modal=modes).modes
    return trusty.subspace.Basis.corotated(hub_held)


def box_surface(low, high):
    """Closed triangle surface of the axis-aligned box between corners `low` and `high`."""
    (x0, y0, z0), (x1, y1, z1) = low, high
    V = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)])
    V = V[[0, 1, 3, 2, 4, 5, 7, 6]]
    F = np.array([[4, 5, 6], [4, 6, 7], [0, 3, 2], [0, 2, 1], [1, 2, 6], [1, 6, 5],
                  [0, 4, 7], [0, 7, 3], [3, 7, 6], [3, 6, 2], [0, 1, 5], [0, 5, 4]], dtype=np.int32)
    return V, F


def weight_plate(mass, hook):
    """A cast-iron weight plate of `mass` (kg) hanging by its centre hole from `hook`, with the
    hook's bar from the hook point down through the hole, as one closed surface pair."""
    radius = np.sqrt(mass / (IRON_DENSITY * np.pi * PLATE_THICK) + PLATE_HOLE ** 2)
    drop = radius + 0.04                              # hook to the plate's centre: clear of the lifted rod
    phi = np.linspace(0, 2 * np.pi, 97)[:-1]
    V, F = swept_disc_surface(phi, [(-PLATE_THICK / 2, np.full(96, radius)),
                                    (PLATE_THICK / 2, np.full(96, radius))], PLATE_HOLE)
    V = V + [hook[0], hook[1] - drop, hook[2]]
    bar = 0.002
    Vb, Fb = box_surface((hook[0] - bar, hook[1] - drop + PLATE_HOLE - bar, hook[2] - bar),
                         (hook[0] + bar, hook[1], hook[2] + bar))
    return np.r_[V, Vb], np.r_[F, Fb + len(V)]


def closed_volume(V, F):
    return np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6


class Scene(NamedTuple):
    world: object
    cup: int
    ring: int
    cam: int
    rod: int
    weight: int
    slide: int        # the cam's push-in drive
    turn: int         # the motor: the cam's turn drive
    brake: int        # holds the output until the cam is in


def build_world(args, gear: Gear, mesh, hub) -> Scene:
    world = trusty.World(backend=args.backend, time_stepping="bdf2", timestep=TIMESTEP,
                         gravity=(0.0, -GRAVITY, 0.0), newton=trusty.NewtonConfig(max_iters=60))
    trusty.contact.enable(world, trusty.contact.Config(dhat=CONTACT_DHAT, kappa=CONTACT_KAPPA))

    material = trusty.StableNeoHookean(youngs_modulus=YOUNGS, poisson_ratio=POISSON)
    basis = cup_basis(mesh, hub, args.modes)
    cup = trusty.subspace.add_hex_body(world, mesh, material, density=DENSITY, basis=basis,
                                       surface_proxy=trusty.subspace.SurfaceProxy(*gear.contact_surface(mesh)))
    trusty.subspace.set_cubature(world, cup, trusty.subspace.fit_cubature(world, cup))
    trusty.contact.set_self_contact(world, cup, False)

    ring = trusty.affine.add_affine_body(world, *gear.circular_spline(), density=DENSITY,
                                         stiffness=RIGID)
    trusty.affine.add_fixed_joint(world, ring, (0, 0, 0), (0.01, 0, 0), (0, 1, 0),
                                  stiffness=RIGID)

    V, F = gear.wave_generator()
    cam = trusty.affine.add_affine_body(world, V + [0, 0, START_GAP], F, density=DENSITY,
                                        stiffness=RIGID)
    h = 0.5 * gear.hub_radius
    carriage = trusty.affine.add_affine_body(world, *box_surface((-h, -h, START_GAP - h),
                                                                 (h, h, START_GAP + h)),
                                             density=DENSITY, stiffness=RIGID)
    rail = trusty.affine.add_prismatic_joint(world, carriage, (0, 0, START_GAP), (0, 0, 1),
                                             stiffness=RIGID)
    spindle = trusty.affine.add_revolute_joint(world, cam, (0, 0, 0), (0, 0, 1), body_j=carriage,
                                               stiffness=RIGID)
    slide = trusty.actuators.add_joint_drive(world, rail, stiffness=SLIDE_DRIVE)
    turn = trusty.actuators.add_joint_drive(world, spindle, stiffness=TURN_DRIVE)
    trusty.contact.exclude_body_from_contact(world, carriage)

    flange = trusty.affine.add_affine_body(world, *gear.output_flange(), density=DENSITY,
                                           stiffness=RIGID)
    bearing = trusty.affine.add_revolute_joint(world, flange, (0, 0, 0), (0, 0, 1),
                                               stiffness=RIGID)
    brake = trusty.actuators.add_joint_drive(world, bearing, stiffness=BRAKE)
    spokes = hub.reshape(-1, 3)[::len(hub) // 3 // HUB_PIN_SPOKES].ravel()
    trusty.constraints.add_pin(world, cup, spokes.tolist(), to=flange,
                               stiffness=HUB_PIN * len(hub) / len(spokes))
    trusty.contact.exclude_body_from_contact(world, flange)

    # A steel rod under the flange, reaching out along -x. A hook looped round the rod near
    # its end holds the plate through its hole, free to swing.
    top = -gear.length - gear.wall
    half = ROD_SIDE / 2
    z = top - half
    rod = trusty.affine.add_affine_body(
        world, *box_surface((-ARM_LENGTH - 0.01, -half, top - ROD_SIDE), (0.01, half, top)),
        density=DENSITY, stiffness=RIGID)
    trusty.affine.add_fixed_joint(world, rod, (0, 0, top), (0.01, 0, 0), (0, 0.01, 0),
                                  body_j=flange, stiffness=RIGID)
    hook = np.array([-ARM_LENGTH, 0.0, z])
    V, F = weight_plate(args.weight, hook)
    c, s = np.cos(PLATE_SWING), np.sin(PLATE_SWING)
    V = hook + (V - hook) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    weight = trusty.affine.add_affine_body(world, V, F, density=args.weight / closed_volume(V, F),
                                           stiffness=RIGID)
    trusty.affine.add_spherical_joint(world, weight, tuple(hook), body_j=rod, stiffness=RIGID)
    for body in (rod, weight):
        trusty.contact.exclude_body_from_contact(world, body)
    return Scene(world, cup, ring, cam, rod, weight, slide, turn, brake)


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------

def hub_angle(rest, now):
    """Turn of the hub nodes about the z axis between two configurations (rad)."""
    a, b = rest[:, :2], now[:, :2]
    return np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))


def step_world(s: Scene, args, gear: Gear, step):
    """Advance step number `step` (from 1): the cam slides into the cup over `push_steps`, then the
    brake lets go and the cam turns."""
    depth = START_GAP + gear.face
    if step > args.push_steps and s.world.alive(s.brake):
        s.world.destroy(s.brake)
    trusty.actuators.set_joint_target(s.world, s.slide, -depth * min(step / args.push_steps, 1.0))
    trusty.actuators.set_joint_target(s.world, s.turn, motor_target(args, step))
    s.world.step()


def motor_target(args, step):
    return np.radians(args.degrees_per_step) * max(step - args.push_steps, 0)


def centre(s: Scene, body):
    """Current centre of a box-shaped body: the mean of its eight corners (m)."""
    return np.asarray(trusty.affine.surface_positions(s.world, body)).mean(axis=0)


def arm_angle(s: Scene):
    """The rod's lift above horizontal (rad)."""
    x, y, _ = centre(s, s.rod)
    return np.arctan2(y, -x)


def run_headless(s: Scene, mesh, hub, args, gear: Gear):
    rest_hub = np.asarray(mesh.vertices)[hub]
    hub_at_start = 0.0
    lift_at_start = 0.0
    iterations = 0
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        step_world(s, args, gear, step)
        iterations += s.world.last_report().iterations
        hub_now = hub_angle(rest_hub, np.asarray(trusty.subspace.deformed_positions(s.world, s.cup))[hub])
        if step == args.push_steps:
            hub_at_start, lift_at_start = hub_now, arm_angle(s)
        if step % 10 == 0 or step == args.steps:
            cam = motor_target(args, step)
            turned = hub_now - hub_at_start
            reduction = cam / turned if abs(turned) > 1e-6 else float("nan")
            print(f"step {step:4d}  cam {np.degrees(cam):7.1f} deg  arm lifted "
                  f"{np.degrees(arm_angle(s) - lift_at_start):6.3f} deg  reduction {reduction:7.2f} "
                  f"(exact {gear.reduction:.0f})  newton {s.world.last_report().iterations:2d}")
    elapsed = time.perf_counter() - start
    print(f"{args.steps} steps in {elapsed:.1f} s: {elapsed / args.steps:.2f} s/step, "
          f"{iterations / args.steps:.1f} Newton iterations/step")


def run_viewer(s: Scene, mesh, args, gear: Gear):
    world = s.world
    ps = init_polyscope(headless=False)
    ps.set_up_dir("y_up")
    quads = boundary_quads(np.asarray(mesh.elements))
    ps_cup = ps.register_surface_mesh("flexspline", trusty.subspace.deformed_positions(world, s.cup),
                                      quads, color=(0.72, 0.74, 0.78), edge_width=0.3)
    _, ring_F = trusty.surface.mesh(world, s.ring)
    ps.register_surface_mesh("circular spline", trusty.affine.surface_positions(world, s.ring),
                             ring_F,
                             color=(0.85, 0.62, 0.30))
    _, cam_F = trusty.surface.mesh(world, s.cam)
    ps_cam = ps.register_surface_mesh("wave generator", trusty.affine.surface_positions(world, s.cam),
                                      cam_F,
                                      color=(0.25, 0.45, 0.75))
    _, rod_F = trusty.surface.mesh(world, s.rod)
    ps_rod = ps.register_surface_mesh("rod", trusty.affine.surface_positions(world, s.rod),
                                      rod_F,
                                      color=(0.62, 0.64, 0.67))
    _, weight_F = trusty.surface.mesh(world, s.weight)
    ps_weight = ps.register_surface_mesh("weight", trusty.affine.surface_positions(world, s.weight),
                                         weight_F,
                                         color=(0.30, 0.31, 0.34))
    # The bench the gear is clamped to (drawn only).
    edge, below = 0.03, -0.03
    ps.register_surface_mesh("bench", *box_surface((-edge, below - 0.03, -0.06), (0.5, below, 0.04)),
                             color=(0.55, 0.40, 0.28))
    plane = ps.add_scene_slice_plane()
    plane.set_pose((0, 0, 0), (0, 1, 0))
    plane.set_draw_plane(False)
    plane.set_draw_widget(False)
    state = {"i": 0, "play": False, "cutaway": True}

    def callback():
        import polyscope.imgui as psim
        _, state["play"] = psim.Checkbox("play", state["play"])
        changed, state["cutaway"] = psim.Checkbox("cutaway", state["cutaway"])
        if changed:
            plane.set_active(state["cutaway"])
        if state["play"] and state["i"] < args.steps:
            state["i"] += 1
            step_world(s, args, gear, state["i"])
            ps_cup.update_vertex_positions(trusty.subspace.deformed_positions(world, s.cup))
            for mesh_, body in ((ps_cam, s.cam), (ps_rod, s.rod), (ps_weight, s.weight)):
                mesh_.update_vertex_positions(trusty.affine.surface_positions(world, body))
        psim.Text(f"step {state['i']} / {args.steps}   "
                  f"cam {np.degrees(trusty.actuators.joint_position(world, s.turn)):.1f} deg   "
                  f"rod {np.degrees(arm_angle(s)):.2f} deg")

    ps.set_user_callback(callback)
    ps.show()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--modes", type=int, default=48,
                   help="vibration modes the cup carries besides its frame; too few and the cam's "
                        "chamfer pushes the cup down instead of spreading its open end (default: 48)")
    p.add_argument("--weight", type=float, default=2.5,
                   help="the weight plate's mass, in kg (default: 2.5)")
    p.add_argument("--push-steps", type=int, default=60,
                   help="steps the cam takes to slide into the cup (default: 60)")
    p.add_argument("--degrees-per-step", type=float, default=1.0,
                   help="cam rotation per step after it is in, in degrees (default: 1)")
    p.add_argument("--steps", type=int, default=1140,
                   help="total simulation steps; the default turns the cam three times (default: 1140)")
    p.add_argument("--backend", choices=["auto", "cpu", "accelerate", "cuda"], default="auto",
                   help="simulator backend (default: auto)")
    p.add_argument("--no-viewer", action="store_true",
                   help="run headless and print the arm's lift against the cam's turn")
    args = p.parse_args()

    gear = Gear()
    mesh, hub = gear.flexspline()
    scene = build_world(args, gear, mesh, hub)
    if args.no_viewer:
        run_headless(scene, mesh, hub, args, gear)
    else:
        run_viewer(scene, mesh, args, gear)


if __name__ == "__main__":
    main()
