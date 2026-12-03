"""Procedural plugs and matching sockets for the MuJoCo insertion scene.

The policy must not depend on one end effector or one connector, so the plug is generated
from a small family of connector types and every dimension is drawn at random per episode:

  nema3   two flat blades + one longer round ground pin (NEMA 5-15-like)
  nema2   two flat blades (NEMA 1-15-like)
  rect1   one rectangular peg (USB-A-like body)
  round1  one round peg (generic pin / barrel connector)

Sizes are plausible ranges, not connector specifications.

Collision: MuJoCo collides each geom as a convex shape, so a socket cannot be one mesh with
holes. Rectangular holes are cut from the face plate on a grid (one box per solid cell).
A single round peg gets a round hole: a ring of boxes tangent to the hole circle, set into a
square opening. A round prong among other prongs (the nema3 pin) gets a square hole.

A body backend does not import this module. It receives an InsertionObject (from
insertion_object()): the plug and socket as MJCF geom fragments plus the few lengths it needs
to mount the plug and place the socket. Every body therefore inserts the same plug into the
same socket.

Frames: plug frame origin at the plug face (where the prongs leave the body), +z along the
prongs toward their tips. Socket frame origin at the centre of the socket face, +z INTO the
socket (the insertion axis, same direction as task +z). Units: metres, kilograms.
"""

import math
from dataclasses import dataclass, field

import numpy as np

PLUG_TYPES = ('nema3', 'nema2', 'rect1', 'round1')

# Socket construction constants.
FACE_HALF = 0.035        # half side of the square socket face plate [m]
FLOOR_THICK = 0.005      # [m]
DEPTH_MARGIN = 0.003     # hole depth = longest prong + this [m]
RING_BOXES = 16          # boxes approximating one round hole
RING_WALL = 0.008        # radial thickness of the ring boxes [m]

# Contact parameters of every plug_* and sock_* geom, through default class "contact".
CONTACT_CLASS = {'condim': '3', 'friction': '0.4', 'solref': '0.002 1',
                 'solimp': '0.95 0.99 0.0005'}


@dataclass
class Prong:
    name: str
    shape: str      # 'box' or 'capsule' (capsule = round prong with a rounded tip)
    cx: float       # centre in the plug frame [m]
    cy: float
    hx: float       # half size; for a capsule hx = hy = radius [m]
    hy: float
    length: float   # from the plug face to the tip [m]


@dataclass
class PlugSpec:
    plug_type: str
    prongs: list = field(default_factory=list)
    body_r: float = 0.018      # plug body radius [m]
    body_len: float = 0.03     # plug body length behind the face [m]
    mass: float = 0.04         # plug mass [kg]

    @property
    def seat_depth(self):
        """Depth of the longest prong tip below the socket face when the plug is seated [m]."""
        return max(p.length for p in self.prongs)

    @property
    def lead_depth(self):
        """How far the longest prong enters before the shortest one reaches the face [m]."""
        return max(p.length for p in self.prongs) - min(p.length for p in self.prongs)


@dataclass
class SocketSpec:
    clearance: float = 0.001   # hole size minus prong size, per axis [m]


def nominal_plug(plug_type='nema3'):
    """Mid-range plug of a type, for tests and previews."""
    return sample_plug(np.random.default_rng(0), plug_type, nominal=True)


def sample_plug(rng, plug_type=None, nominal=False):
    """Draw a plug: a type (uniform over PLUG_TYPES unless given) and its dimensions."""
    if plug_type is None:
        plug_type = PLUG_TYPES[rng.integers(len(PLUG_TYPES))]

    def u(lo, hi):
        return 0.5 * (lo + hi) if nominal else float(rng.uniform(lo, hi))

    mm = 1e-3
    if plug_type in ('nema3', 'nema2'):
        bw, bt, bl = u(5.5, 7.0) * mm, u(1.4, 2.0) * mm, u(14.0, 18.0) * mm
        dx = u(11.5, 14.0) * mm
        # Blades side by side along x, each standing on edge: the thin side (bt) faces
        # the other blade, the wide side (bw) runs along y, as on a NEMA plug.
        prongs = [Prong('blade_l', 'box', -dx / 2, 0.0, bt / 2, bw / 2, bl),
                  Prong('blade_r', 'box', +dx / 2, 0.0, bt / 2, bw / 2, bl)]
        if plug_type == 'nema3':
            d = u(4.0, 5.5) * mm
            prongs.append(Prong('pin', 'capsule', 0.0, u(10.0, 13.0) * mm, d / 2, d / 2,
                                bl + u(1.5, 4.0) * mm))
    elif plug_type == 'rect1':
        prongs = [Prong('peg', 'box', 0.0, 0.0, u(8.0, 14.0) * mm / 2, u(3.0, 6.0) * mm / 2,
                        u(10.0, 14.0) * mm)]
    elif plug_type == 'round1':
        d = u(5.0, 12.0) * mm
        prongs = [Prong('peg', 'capsule', 0.0, 0.0, d / 2, d / 2, u(10.0, 20.0) * mm)]
    else:
        raise ValueError(f'unknown plug type {plug_type!r}')

    reach = max(math.hypot(abs(p.cx) + p.hx, abs(p.cy) + p.hy) for p in prongs)
    return PlugSpec(plug_type, prongs, body_r=reach + u(4.0, 8.0) * mm,
                    body_len=u(20.0, 35.0) * mm, mass=u(0.02, 0.06))


def sample_clearance(rng, lo=0.0005, hi=0.0015):
    """Clearance per episode [m], uniform in [lo, hi]."""
    return float(rng.uniform(lo, hi))


def _fmt(*v):
    return ' '.join(f'{x:.6g}' for x in v)


def plug_geoms_xml(p: PlugSpec, prefix='plug_'):
    """Geoms of the plug, placed inside a body whose frame is the plug frame."""
    m_prong = 0.1 * p.mass / len(p.prongs)
    out = [f'<geom name="{prefix}body" type="cylinder" size="{_fmt(p.body_r, p.body_len / 2)}" '
           f'pos="0 0 {-p.body_len / 2:.6g}" mass="{0.9 * p.mass:.6g}" rgba="0.15 0.15 0.15 1" '
           f'class="contact"/>']
    # A ring of boxes reaches RING_WALL beyond the hole and would cut into neighbouring
    # holes, so it is used only for a single round peg; a round prong among others gets a
    # square hole of side (diameter + clearance).
    use_ring = len(p.prongs) == 1 and p.prongs[0].shape == 'capsule'
    for pr in p.prongs:
        if use_ring:
            r = pr.hx
            out.append(f'<geom name="{prefix}{pr.name}" type="capsule" '
                       f'size="{r:.6g} {(pr.length - r) / 2:.6g}" '
                       f'pos="{_fmt(pr.cx, pr.cy, (pr.length - r) / 2)}" mass="{m_prong:.6g}" '
                       f'rgba="0.85 0.7 0.3 1" class="contact"/>')
        else:
            out.append(f'<geom name="{prefix}{pr.name}" type="box" '
                       f'size="{_fmt(pr.hx, pr.hy, pr.length / 2)}" '
                       f'pos="{_fmt(pr.cx, pr.cy, pr.length / 2)}" mass="{m_prong:.6g}" '
                       f'rgba="0.85 0.7 0.3 1" class="contact"/>')
    return '\n'.join(out)


def socket_depth(p: PlugSpec):
    return p.seat_depth + DEPTH_MARGIN


def socket_geoms_xml(p: PlugSpec, s: SocketSpec, prefix='sock_', rgba='0.9 0.9 0.88 1'):
    """Boxes forming the socket, placed inside a body whose frame is the socket frame.

    Returns (xml, number of geoms).
    """
    depth = socket_depth(p)
    c = s.clearance / 2
    rect_holes, ring_xml = [], []
    # A ring of boxes reaches RING_WALL beyond the hole and would cut into neighbouring
    # holes, so it is used only for a single round peg; a round prong among others gets a
    # square hole of side (diameter + clearance).
    use_ring = len(p.prongs) == 1 and p.prongs[0].shape == 'capsule'
    for pr in p.prongs:
        if use_ring:
            R = pr.hx + c                    # round hole radius
            half = R + RING_WALL / 2         # square opening cut from the plate
            rect_holes.append((pr.cx - half, pr.cx + half, pr.cy - half, pr.cy + half))
            t_half = (R + RING_WALL) * math.tan(math.pi / RING_BOXES)
            for k in range(RING_BOXES):
                a = 2 * math.pi * k / RING_BOXES
                rc = R + RING_WALL / 2
                ring_xml.append(
                    f'<geom name="{prefix}{pr.name}_ring{k}" type="box" '
                    f'size="{_fmt(RING_WALL / 2, t_half, depth / 2)}" '
                    f'pos="{_fmt(pr.cx + rc * math.cos(a), pr.cy + rc * math.sin(a), depth / 2)}" '
                    f'euler="0 0 {math.degrees(a):.6g}" rgba="{rgba}" class="contact"/>')
        else:
            rect_holes.append((pr.cx - pr.hx - c, pr.cx + pr.hx + c,
                               pr.cy - pr.hy - c, pr.cy + pr.hy + c))

    F = FACE_HALF
    xs = sorted({-F, F, *[h[0] for h in rect_holes], *[h[1] for h in rect_holes]})
    ys = sorted({-F, F, *[h[2] for h in rect_holes], *[h[3] for h in rect_holes]})

    def in_hole(x, y):
        return any(h[0] < x < h[1] and h[2] < y < h[3] for h in rect_holes)

    out, k = [], 0
    for j in range(len(ys) - 1):          # row by row, merging solid cells along x
        y0, y1 = ys[j], ys[j + 1]
        i = 0
        while i < len(xs) - 1:
            if in_hole((xs[i] + xs[i + 1]) / 2, (y0 + y1) / 2):
                i += 1
                continue
            i0 = i
            while i < len(xs) - 1 and not in_hole((xs[i] + xs[i + 1]) / 2, (y0 + y1) / 2):
                i += 1
            x0, x1 = xs[i0], xs[i]
            out.append(f'<geom name="{prefix}face_{k}" type="box" '
                       f'size="{_fmt((x1 - x0) / 2, (y1 - y0) / 2, depth / 2)}" '
                       f'pos="{_fmt((x0 + x1) / 2, (y0 + y1) / 2, depth / 2)}" '
                       f'rgba="{rgba}" class="contact"/>')
            k += 1
    out += ring_xml
    out.append(f'<geom name="{prefix}floor" type="box" size="{_fmt(F, F, FLOOR_THICK / 2)}" '
               f'pos="0 0 {depth + FLOOR_THICK / 2:.6g}" rgba="{rgba}" class="contact"/>')
    return '\n'.join(out), len(out)


@dataclass
class InsertionObject:
    """One episode's plug and socket, in the form a body backend mounts and places.

    plug_geoms_xml   geoms named plug_*, in the plug frame
    socket_geoms_xml geoms named sock_*, in the socket frame
    contact_class    geom attributes of default class "contact", which every geom above uses
    plug_body_len    plug frame origin to the back of the plug body, along plug -z [m]
    seat_depth       plug face to the longest prong tip [m]
    lead_depth       longest minus shortest prong [m]
    socket_half_xy   half side of the socket face plate [m]
    socket_bottom_z  socket face to the underside of the floor plate, along socket +z [m]
    """
    plug_geoms_xml: str
    socket_geoms_xml: str
    contact_class: dict
    plug_body_len: float
    seat_depth: float
    lead_depth: float
    socket_half_xy: float
    socket_bottom_z: float


def insertion_object(p: PlugSpec, clearance):
    """The InsertionObject for plug p and a socket with this clearance [m]."""
    sock_xml, _ = socket_geoms_xml(p, SocketSpec(clearance=clearance))
    return InsertionObject(plug_geoms_xml=plug_geoms_xml(p), socket_geoms_xml=sock_xml,
                           contact_class=dict(CONTACT_CLASS), plug_body_len=p.body_len,
                           seat_depth=p.seat_depth, lead_depth=p.lead_depth,
                           socket_half_xy=FACE_HALF,
                           socket_bottom_z=socket_depth(p) + FLOOR_THICK)
