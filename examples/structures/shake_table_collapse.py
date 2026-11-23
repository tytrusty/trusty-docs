"""A four-story steel building on a shake table, shaken until it collapses.

A steel moment frame of square-tube columns and wide-flange girders carries concrete floors. Its columns stand on
base plates welded to a 15 x 20 m shake table, which follows the 1995 Kobe (JR Takatori) ground motion in all
three directions. Every member is a solid; the joints are welds, and every body touches every body it is not
welded to through frictional contact. It models the 2007 E-Defense full-scale collapse test.

Usage:
    python examples/structures/shake_table_collapse.py              # live polyscope
    python examples/structures/shake_table_collapse.py --no-viewer  # print the story drifts every step
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

import trusty

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import init_polyscope   # noqa: E402

RECORD = Path(__file__).resolve().parent.parent / "data" / "kobe_takatori_1995.txt"

G = 9.80665
MM = 1e-3
DT = 0.01                # s
REST = 1.0               # s of rest before the record, for the building to settle under gravity

# Gridlines A, B at x = 0, 6 m; 1, 2, 3 at y = 0, 5, 10 m.
XS, YS = (0.0, 6.0), (0.0, 5.0, 10.0)
STORY = (3.875, 3.5, 3.5, 3.5)                           # m, floor to floor
FLOORS = tuple(np.cumsum(STORY))                         # 2F, 3F, 4F, RF levels above the column base
FLOOR_NAMES = ("2F", "3F", "4F", "RF")
SLAB = (0.175, 0.175, 0.175, 0.150)                      # m, floor slab thickness
COLUMN = dict(b=300, t=9)                                # mm, square tube, every story
# H-sections (depth, flange width, web thickness, flange thickness) in mm, per floor 2F..RF
G1 = [(400, 200, 8, 13), (396, 199, 7, 11), (350, 175, 7, 11), (346, 174, 6, 9)]       # lines A, B (span y)
G11 = [(400, 200, 8, 13), (400, 200, 8, 13), (350, 175, 7, 11), (346, 174, 6, 9)]     # lines 1, 3 (span x)
G12 = [(390, 200, 10, 16), (400, 200, 8, 13), (340, 175, 9, 14), (346, 174, 6, 9)]    # line 2 (span x)
DIAPHRAGM_OVERHANG = 25 * MM
BASE_PLATE = dict(t=50 * MM, half=250 * MM)              # steel plate under each column
TABLE = dict(half_x=7.5, half_y=10.0, t=0.3, cell=1.5)   # m
HOLE_GAP = 0.01          # m, slab clearance around each column
SPLIT_ABOVE = 0.25       # m above the 2F level where the first-story column ends and the upper column begins

# Steel yield stress and linear hardening slope (MPa) fitted to coupon tests; girders use their flange's.
STEEL = {
    "RHS300": (331.0, 501.0),
    (400, 200): (326.0, 1406.0), (396, 199): (311.3, 1575.0), (350, 175): (301.7, 1544.0),
    (346, 174): (332.9, 1381.0), (390, 200): (297.1, 1448.0), (340, 175): (308.6, 1579.0),
    "diaphragm": (349.0, 1436.0),
    "base_plate": (378.0, 1207.0),
}
E_STEEL, NU_STEEL = 205e9, 0.3
KINEMATIC_SHARE = 0.5    # of the hardening slope
E_CONCRETE, NU_CONCRETE = 23e9, 0.2
DHAT, FRICTION = 1e-3, 0.3

# Weight (kN) each floor slab carries: the floor itself and half of the walls and equipment above and below.
SLAB_WEIGHT_KN = (311 + (111 + 88) / 2, 315 + (103 + 111) / 2, 325 + (114 + 103) / 2, 545 + 114 / 2)


class MeshSizes(NamedTuple):
    """Element sizes (m). Damage can only localise where the mesh is fine, here the ends of the first-story columns."""
    wall_first: float        # across a first-story column wall
    wall_upper: float
    column_fine: float       # along a column, near the fine bands
    column_fine_upper: float
    column_coarse: float
    fine_band: float         # distance from a fine level within which columns are fine
    flange: float
    web: float
    girder: float            # along a girder
    diaphragm: float
    slab: float


MESHES = {
    "hybrid": MeshSizes(0.05, 0.14, 0.05, 0.5, 0.5, 0.6, 0.09, 0.18, 0.5, 0.12, 0.8),
    "lean": MeshSizes(0.07, 0.14, 0.07, 0.5, 0.5, 0.35, 0.09, 0.18, 0.5, 0.12, 0.8),
}


@dataclass
class Part:
    name: str
    X: np.ndarray
    H: np.ndarray
    kind: str                       # column / girder / diaphragm / base_plate / slab / table
    material: object = None
    density: float = 7850.0
    body: int = -1
    meta: dict = field(default_factory=dict)


class Scene(NamedTuple):
    world: object
    parts: list[Part]
    table_pin: int
    table_rest: np.ndarray          # rest positions of the pinned table nodes
    displacement: np.ndarray        # (steps + 1, 3) table displacement at each step, m


# ---------------------------------------------------------------- meshing
def spaced(a, b, h):
    return np.linspace(a, b, max(1, int(np.ceil(abs(b - a) / h - 1e-9))) + 1)


def grid(ss, ps, qs, keep, to_world):
    """Hexes on the tensor grid ss x ps x qs, cells kept by keep(jp, jq), mapped by a proper rigid to_world."""
    ns, np_, nq = len(ss) - 1, len(ps) - 1, len(qs) - 1
    g = trusty.make_beam_hex_mesh(size=(ns, np_, nq), res=(ns, np_, nq))
    V = np.rint(np.asarray(g.vertices)).astype(int)
    H = np.asarray(g.elements)
    c = V[H].mean(axis=1)
    H = H[keep(np.floor(c[:, 1]).astype(int), np.floor(c[:, 2]).astype(int))]
    used, H = np.unique(H, return_inverse=True)
    V = V[used]
    return to_world(ss[V[:, 0]], ps[V[:, 1]], qs[V[:, 2]]), H.reshape(-1, 8)


def graded(a, b, fine_at, h_fine, h_coarse, band):
    """Points from a to b, h_fine within `band` of any of fine_at, h_coarse elsewhere."""
    pts = [a]
    while pts[-1] < b - 1e-9:
        z = pts[-1]
        near = min(abs(z - f) for f in fine_at) < band
        pts.append(min(b, z + (h_fine if near else h_coarse)))
    if b - pts[-2] < 0.3 * h_fine:          # no sliver at the end
        pts.pop(-2)
    return np.array(pts)


def steel(key):
    fy, hardening = STEEL[key]
    return trusty.HenckyVonMises(youngs_modulus=E_STEEL, poisson_ratio=NU_STEEL, yield_stress=fy * 1e6,
                                 isotropic_hardening=(1 - KINEMATIC_SHARE) * hardening * 1e6,
                                 kinematic_hardening=KINEMATIC_SHARE * hardening * 1e6)


def column(name, x0, y0, z0, z1, h_wall, fine_at, h_fine, h_coarse, band, z_rows):
    """Square tube from z0 to z1: h_wall cells across each wall, rows h_fine within `band` of fine_at and
    h_coarse elsewhere, plus a row at every z in z_rows (the diaphragm faces) so each diaphragm has column nodes
    inside it to weld."""
    b, t = COLUMN["b"] * MM, COLUMN["t"] * MM
    n = max(2, int(round((b - 2 * t) / h_wall)))
    c = np.concatenate([[-b / 2], np.linspace(-b / 2 + t, b / 2 - t, n + 1), [b / 2]])
    last = len(c) - 2
    zs = graded(z0, z1, fine_at or [z0], h_fine, h_coarse, band)
    rows = np.asarray(sorted(z for z in z_rows if z0 < z < z1))
    if len(rows):
        zs = np.sort(np.concatenate([zs[np.min(np.abs(zs[:, None] - rows[None, :]), axis=1) > min(h_fine, h_coarse) / 3],
                                     rows]))
    X, H = grid(zs, c, c, lambda jp, jq: (jp == 0) | (jp == last) | (jq == 0) | (jq == last),
                lambda s, p, q: np.stack([x0 + p, y0 + q, s], 1))
    return Part(name, X, H, "column", steel("RHS300"), meta=dict(x0=x0, y0=y0, z=(z0, z1)))


def girder(name, sec, along, at, z_top, lo, hi, sizes):
    """H-section spanning `along` ('x' or 'y') from lo to hi, at the other coordinate `at`, top of steel z_top."""
    d, bf, tw, tf = (v * MM for v in sec)
    na = max(1, int(round((bf - tw) / 2 / sizes.flange)))
    w = np.concatenate([np.linspace(-bf / 2, -tw / 2, na + 1), np.linspace(tw / 2, bf / 2, na + 1)])
    zz = np.concatenate([[-d], spaced(-d + tf, -tf, sizes.web), [0.0]])
    ss = spaced(lo, hi, sizes.girder)
    lastz = len(zz) - 2
    keep = lambda ja, jz: (jz == 0) | (jz == lastz) | (ja == na)
    # both maps are proper rotations (determinant +1), so the hexes keep their orientation
    if along == "x":
        X, H = grid(ss, w, zz, keep, lambda s, p, q: np.stack([s, at + p, z_top + q], 1))
    else:
        X, H = grid(ss, w, zz, keep, lambda s, p, q: np.stack([at - p, s, z_top + q], 1))
    return Part(name, X, H, "girder", steel((sec[0], sec[1])),
                meta=dict(sec=sec, along=along, at=at, z_top=z_top, lo=lo, hi=hi))


def plate(name, x0, y0, half, z_lo, z_hi, h, kind, material, half_y=None):
    half_y = half if half_y is None else half_y
    xs = spaced(x0 - half, x0 + half, h)
    ys = spaced(y0 - half_y, y0 + half_y, h)
    X, H = grid(xs, ys, np.array([z_lo, z_hi]), lambda jp, jq: np.ones_like(jp, bool),
                lambda s, p, q: np.stack([s, p, q], 1))
    return Part(name, X, H, kind, material, meta=dict(x0=x0, y0=y0, half=half, half_y=half_y, z=(z_lo, z_hi)))


def slab(name, z_bot, thick, h):
    """Floor slab over the whole plan (to the column outer faces), with a clearance hole at each column."""
    m = COLUMN["b"] / 2 * MM
    hx = sorted({v for x in XS for v in (x - m - HOLE_GAP, x + m + HOLE_GAP)})
    hy = sorted({v for y in YS for v in (y - m - HOLE_GAP, y + m + HOLE_GAP)})
    xs = np.unique(np.concatenate([spaced(XS[0] - m, XS[-1] + m, h), hx]))
    ys = np.unique(np.concatenate([spaced(YS[0] - m, YS[-1] + m, h), hy]))
    xs, ys = xs[(xs >= XS[0] - m - 1e-9) & (xs <= XS[-1] + m + 1e-9)], ys[(ys >= YS[0] - m - 1e-9) & (ys <= YS[-1] + m + 1e-9)]
    X, H = grid(xs, ys, np.array([z_bot, z_bot + thick]), lambda jp, jq: np.ones_like(jp, bool),
                lambda s, p, q: np.stack([s, p, q], 1))
    c = X[H].mean(axis=1)
    inside = np.zeros(len(H), bool)
    for x in XS:
        for y in YS:
            inside |= (np.abs(c[:, 0] - x) < m + HOLE_GAP) & (np.abs(c[:, 1] - y) < m + HOLE_GAP)
    H = H[~inside]
    used, H = np.unique(H, return_inverse=True)
    return Part(name, X[used], H.reshape(-1, 8), "slab")


def diaphragm_levels(f):
    """(top, bottom) diaphragm z ranges at floor f: one at the shared top flange, one spanning every bottom flange."""
    z_top = FLOORS[f] - SLAB[f]                          # top of steel = floor level - slab
    secs = [G1[f], G11[f], G12[f]]
    top = (z_top - max(s[3] for s in secs) * MM - 6 * MM, z_top)
    bot = (z_top - max(s[0] for s in secs) * MM - 3 * MM, z_top - min(s[0] - s[3] for s in secs) * MM + 3 * MM)
    return top, bot


def build_parts(sizes: MeshSizes) -> list[Part]:
    parts = []
    cols = {}                       # (i, j) -> [first-story column, upper column]
    z_rows = [z for f in range(len(FLOORS)) for lv in diaphragm_levels(f) for z in lv]
    z_split = FLOORS[0] + SPLIT_ABOVE
    hinge_top = diaphragm_levels(0)[1][0]            # underside of the 2F girders
    for i, x in enumerate(XS):
        for j, y in enumerate(YS):
            tag = f"{'AB'[i]}{j + 1}"
            z0 = BASE_PLATE["t"]
            parts.append(plate(f"base_{tag}", x, y, BASE_PLATE["half"], 0.0, z0, sizes.diaphragm, "base_plate",
                               steel("base_plate")))
            lower = column(f"col1_{tag}", x, y, z0, z_split, sizes.wall_first, [z0, hinge_top], sizes.column_fine,
                           sizes.column_coarse, sizes.fine_band, z_rows)
            upper = column(f"colU_{tag}", x, y, z_split, FLOORS[-1] + 0.05, sizes.wall_upper, list(FLOORS[1:]),
                           sizes.column_fine_upper, sizes.column_coarse, sizes.fine_band, z_rows)
            parts += [lower, upper]
            cols[(i, j)] = [lower, upper]
    m = COLUMN["b"] / 2 * MM
    girders, diaphragms = [], []
    for f, z in enumerate(FLOORS):
        z_top = z - SLAB[f]
        levels = diaphragm_levels(f)
        for (i, j), pair in cols.items():
            col = pair[0 if f == 0 else 1]
            for tag, (lo, hi) in zip(("top", "bot"), levels):
                d = plate(f"dia_{FLOOR_NAMES[f]}_{tag}_{'AB'[i]}{j + 1}", XS[i], YS[j], m + DIAPHRAGM_OVERHANG, lo, hi,
                          sizes.diaphragm, "diaphragm", steel("diaphragm"))
                d.meta.update(column=col.name, floor=f, tag=tag)
                diaphragms.append(d)
        # G1 along y on lines A and B, G11 along x on lines 1 and 3, G12 along x on line 2.
        for i, x in enumerate(XS):
            for j in range(len(YS) - 1):
                g = girder(f"G1_{FLOOR_NAMES[f]}_{'AB'[i]}{j + 1}{j + 2}", G1[f], "y", x, z_top, YS[j] + m, YS[j + 1] - m, sizes)
                g.meta.update(ends=[cols[(i, j)][f > 0].name, cols[(i, j + 1)][f > 0].name], floor=f)
                girders.append(g)
        for j, y in enumerate(YS):
            sec = G12[f] if j == 1 else G11[f]
            g = girder(f"G1{2 if j == 1 else 1}_{FLOOR_NAMES[f]}_{j + 1}", sec, "x", y, z_top, XS[0] + m, XS[1] - m, sizes)
            g.meta.update(ends=[cols[(0, j)][f > 0].name, cols[(1, j)][f > 0].name], floor=f)
            girders.append(g)
    parts += girders + diaphragms
    for f, z in enumerate(FLOORS):
        s = slab(f"slab_{FLOOR_NAMES[f]}", z - SLAB[f], SLAB[f], sizes.slab)
        e = s.X[s.H]
        volume = np.abs(np.prod(e.max(axis=1) - e.min(axis=1), axis=1)).sum()
        s.density = SLAB_WEIGHT_KN[f] * 1e3 / G / volume        # the floor's mass is spread over the slab
        s.material = trusty.StableNeoHookean(youngs_modulus=E_CONCRETE, poisson_ratio=NU_CONCRETE)
        s.meta.update(floor=f)
        parts.append(s)
    # the shake table: a stiff plate whose top is the column base level
    table = plate("table", 3.0, 5.0, TABLE["half_x"], -TABLE["t"], 0.0, TABLE["cell"], "table",
                  trusty.StableNeoHookean(youngs_modulus=2e12, poisson_ratio=0.3), half_y=TABLE["half_y"])
    table.density = 1000.0
    return parts + [table]


# ---------------------------------------------------------------- ground motion
def table_motion(scale: float, t1: float, f_hp: float = 0.1) -> np.ndarray:
    """(steps + 1, 3) table displacement (m) at every step, columns x, y, z, from the three-component record
    (m/s2, 0.01 s): EW -> x, NS -> y, UD -> z. The record is high-passed at f_hp (Hz) and integrated twice in
    the frequency domain, so the table ends where it started; REST seconds of stillness come first."""
    rec = np.loadtxt(RECORD)                             # columns: t, NS, EW, UD
    rdt = rec[1, 0] - rec[0, 0]
    acc = rec[:, [2, 1, 3]] * scale
    n = len(acc)
    N = 1 << int(np.ceil(np.log2(4 * n)))
    f = np.fft.rfftfreq(N, rdt)
    hp = np.where(f > 0, 1.0 / np.sqrt(1.0 + (f_hp / np.maximum(f, 1e-12)) ** 8), 0.0)
    w2 = np.where(f > 0, (2 * np.pi * f) ** 2, 1.0)
    u = np.fft.irfft(-np.fft.rfft(acc, N, axis=0) * (hp / w2)[:, None], N, axis=0)[:n]
    tr = rec[:, 0] - rec[0, 0]
    t = np.arange(0.0, REST + t1 + 1e-9, DT)
    tt = np.clip(t - REST, 0.0, None)
    U = np.stack([np.interp(tt, tr, u[:, k]) for k in range(3)], 1)
    return U - U[0]


# ---------------------------------------------------------------- scene
def weld(world, parts: list[Part]) -> None:
    """Weld the members together: exact ties between nodes of one body and the surface of another."""
    by = {p.name: p for p in parts}
    tol = 1e-7
    held = {p.name: set() for p in parts}
    m = COLUMN["b"] / 2 * MM

    def tie(p, nodes, anchor):
        nodes = [int(i) for i in nodes if int(i) not in held[p.name]]
        held[p.name].update(nodes)
        if nodes:
            trusty.constraints.add_pin(world, p.body, nodes, to=anchor.body)

    # Base plates are welded to the table and each first-story column to its plate. The columns are not welded
    # to the table, so a folded column still meets it in contact.
    for p in parts:
        if p.kind == "base_plate":
            tie(p, np.flatnonzero(p.X[:, 2] < tol), by["table"])
        if p.name.startswith("col1_"):
            tie(p, np.flatnonzero(np.abs(p.X[:, 2] - BASE_PLATE["t"]) < tol), by["base_" + p.name[5:]])
    # Each upper column sits on its first-story column.
    for p in parts:
        if p.name.startswith("colU_"):
            tie(p, np.flatnonzero(np.abs(p.X[:, 2] - p.meta["z"][0]) < tol), by["col1_" + p.name[5:]])
    # Columns pass through their diaphragms: the tube nodes inside each plate are welded to it.
    dias = [p for p in parts if p.kind == "diaphragm"]
    for d in dias:
        col = by[d.meta["column"]]
        z_lo, z_hi = d.meta["z"]
        inside = (col.X[:, 2] >= z_lo - tol) & (col.X[:, 2] <= z_hi + tol)
        tie(col, np.flatnonzero(inside), d)
    # Girders: flange ends into the diaphragm overhang, web end onto the column face.
    for g in (p for p in parts if p.kind == "girder"):
        ax = 0 if g.meta["along"] == "x" else 1
        for end, col_name in zip((g.meta["lo"], g.meta["hi"]), g.meta["ends"]):
            near = np.abs(g.X[:, ax] - end) <= DIAPHRAGM_OVERHANG + tol
            for d in (q for q in dias if q.meta["column"] == col_name and q.meta["floor"] == g.meta["floor"]):
                z_lo, z_hi = d.meta["z"]
                tie(g, np.flatnonzero(near & (g.X[:, 2] >= z_lo - tol) & (g.X[:, 2] <= z_hi + tol)), d)
            tie(g, np.flatnonzero(np.abs(g.X[:, ax] - end) < tol), by[col_name])
    # Floors: girder top flanges and top diaphragms carry the slab.
    for s in (p for p in parts if p.kind == "slab"):
        z_bot = s.X[:, 2].min()
        for p in parts:
            if p.kind == "girder" and p.meta["floor"] == s.meta["floor"]:
                tie(p, np.flatnonzero(np.abs(p.X[:, 2] - z_bot) < tol), s)
            if p.kind == "diaphragm" and p.meta["floor"] == s.meta["floor"] and p.meta["tag"] == "top":
                X = p.X
                in_plan = ((X[:, 0] >= XS[0] - m - tol) & (X[:, 0] <= XS[-1] + m + tol) &
                           (X[:, 1] >= YS[0] - m - tol) & (X[:, 1] <= YS[-1] + m + tol))
                under = (np.abs(X[:, 2] - z_bot) < tol) & in_plan & (
                    (np.abs(X[:, 0] - p.meta["x0"]) > m + HOLE_GAP - tol) |
                    (np.abs(X[:, 1] - p.meta["y0"]) > m + HOLE_GAP - tol))
                tie(p, np.flatnonzero(under), s)


def build_scene(backend: str, mesh: str, scale: float, t1: float) -> Scene:
    """The building on its table, ready to follow `scale` times the record for `t1` seconds."""
    parts = build_parts(MESHES[mesh])
    world = trusty.World(backend=backend, gravity=(0.0, 0.0, -G), time_stepping="bdf2", timestep=DT,
                         newton=trusty.NewtonConfig(max_iters=100, tolerance=1e-5))
    # Quadratic hexes: the tube walls are one element thick and have to bend.
    for p in parts:
        p.body = trusty.fem.add_hex_solid(world, trusty.make_hex_mesh(p.X, p.H), p.material, p.density,
                                          order=trusty.fem.ElementOrder.QuadraticSerendipity)
        p.X = np.asarray(trusty.fem.read_positions(world, p.body))      # with the mid-edge nodes
    weld(world, parts)
    # The table follows the ground through stiff springs on its underside.
    table = next(p for p in parts if p.kind == "table")
    nodes = np.flatnonzero(table.X[:, 2] < -TABLE["t"] + 1e-7)
    pin = trusty.constraints.add_pin(world, table.body, nodes.tolist(), targets=table.X[nodes],
                                     stiffness=1e12 / len(nodes))
    trusty.contact.enable(world, trusty.contact.Config(dhat=DHAT))
    for p in parts:
        trusty.contact.set_self_contact(world, p.body, p.kind != "table")
        trusty.contact.set_body_friction(world, p.body, FRICTION)
    return Scene(world, parts, pin, table.X[nodes], table_motion(scale, t1))


def advance(s: Scene, step: int) -> None:
    """Move the table's pins to where the record puts it at the end of `step`, then step."""
    trusty.constraints.set_pin_targets(s.world, s.table_pin, s.table_rest + s.displacement[step + 1])
    s.world.step()


def positions(s: Scene, p: Part) -> np.ndarray:
    return np.asarray(trusty.fem.read_positions(s.world, p.body))


def run_viewer(s: Scene) -> None:
    ps = init_polyscope(headless=False)
    steel_parts = [p for p in s.parts if p.kind not in ("slab", "table")]
    meshes = {p.name: ps.register_surface_mesh(p.name, p.X, np.asarray(trusty.fem.read_surface_triangles(s.world, p.body)))
              for p in s.parts}
    state = {"i": 0, "playing": False}
    steps = len(s.displacement) - 1

    def callback():
        import polyscope.imgui as psim
        _, state["playing"] = psim.Checkbox("play", state["playing"])
        psim.SameLine()
        if (psim.Button("step") or state["playing"]) and state["i"] < steps:
            advance(s, state["i"])
            state["i"] += 1
            for p in s.parts:
                meshes[p.name].update_vertex_positions(positions(s, p))
            for p in steel_parts:
                meshes[p.name].add_scalar_quantity(
                    "von Mises (Pa)", np.asarray(trusty.fem.read_von_mises(s.world, p.body)),
                    cmap="turbo", vminmax=(0.0, 450e6), enabled=True)
        psim.Text(f"step {state['i']} / {steps}   record time {state['i'] * DT - REST:.2f} s")

    ps.set_user_callback(callback)
    ps.show()


def run_headless(s: Scene) -> None:
    slabs = [p for p in s.parts if p.kind == "slab"]
    plastic = [p for p in s.parts if p.kind in ("column", "girder", "diaphragm", "base_plate")]
    heights = np.array([FLOORS[0], *np.diff(FLOORS)])
    print(f"{len(s.parts)} parts, {sum(len(p.H) for p in s.parts)} hexes, {3 * sum(len(p.X) for p in s.parts)} DOFs; "
          f"{len(s.displacement) - 1} steps; peak table displacement (cm) {np.round(np.abs(s.displacement).max(0) * 100, 1)}",
          flush=True)
    for i in range(len(s.displacement) - 1):
        t0 = time.perf_counter()
        advance(s, i)
        wall = time.perf_counter() - t0
        r = s.world.last_report()
        # slab centres relative to the table, then the angle each story's floor has leaned by
        floors = np.array([(positions(s, p) - p.X).mean(0) - s.displacement[i + 1] for p in slabs])
        rel = np.vstack([np.zeros(3), floors])
        drift = (rel[1:, :2] - rel[:-1, :2]) / heights[:, None]
        eps = max(np.asarray(trusty.fem.read_plastic_strain(s.world, p.body)).max() for p in plastic)
        print(f"{i + 1:5d} t={(i + 1) * DT - REST:6.2f}s 1st drift=({drift[0, 0]:+.4f},{drift[0, 1]:+.4f}) "
              f"max story drift={np.abs(drift).max():.4f} roof dz={floors[-1, 2] * 1e3:+6.1f}mm eps={eps:.3f} "
              f"it={r.iterations:2d} conv={int(r.converged)} {wall:5.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scale", type=float, default=2.0,
                    help="ground motion relative to the record (1 is the record, 2 twice as strong)")
    ap.add_argument("--t1", type=float, default=7.8, help="record time to simulate to (s)")
    ap.add_argument("--mesh", default="hybrid", choices=sorted(MESHES),
                    help="hybrid refines the ends of the first-story columns; lean is coarser and "
                         "faster, and its columns fold less readily")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "accelerate", "cuda"])
    ap.add_argument("--no-viewer", action="store_true", help="headless: print the story drifts every step")
    args = ap.parse_args()
    s = build_scene(args.backend, args.mesh, args.scale, args.t1)
    if args.no_viewer:
        run_headless(s)
    else:
        run_viewer(s)


if __name__ == "__main__":
    main()
