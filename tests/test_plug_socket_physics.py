"""Physics checks of the procedural plug/socket, independent of the arm.

The plug hangs from a carrier with x, y, z slides and a z hinge, each a stiff position servo
(stand-in for a position-servoed arm; sideways it is very stiff so the sim cannot be helped
by a soft holder). The z servo target is PUSH_PAST below the seated height, so the plug is
pushed into the socket with about KZ * PUSH_PAST + carrier weight.

Checks per plug type and clearance:
  aligned            -> must seat (plug face flush, longest prong at seat_depth)
  edge test          -> offset so every prong overhangs its hole edge by 0.05 mm along
                        task x; a flat-tipped plug must NOT seat; a round tip may self-centre
  3 mm offset        -> must not seat
  overlap            -> deepest interpenetration of any contact, reported against clearance
"""
import mujoco
import pytest

from portable_force_skill.tasks.plug_socket import (PLUG_TYPES, SocketSpec, nominal_plug,
                                                   plug_geoms_xml, socket_geoms_xml)

SOCK_Z = 0.10            # world z of the socket face
KZ = 2000.0              # [N/m] z servo stiffness
PUSH_PAST = 0.0025       # [m] servo target below the seated height -> ~5 N plus weight
SOLREF = '0.002 1'
SOLIMP = '0.95 0.99 0.0005'

CLEARANCES_M = (0.0005, 0.001, 0.0015)


def build(p, s):
    sock, _ = socket_geoms_xml(p, s)
    xml = f"""
<mujoco>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default><default class="contact">
    <geom condim="3" friction="0.4" solref="{SOLREF}" solimp="{SOLIMP}"/>
  </default></default>
  <worldbody>
    <body name="socket" pos="0 0 {SOCK_Z}" euler="180 0 0">{sock}</body>
    <body name="carrier" pos="0 0 0.2">
      <joint name="sx" type="slide" axis="1 0 0" damping="500"/>
      <joint name="sy" type="slide" axis="0 1 0" damping="500"/>
      <joint name="sz" type="slide" axis="0 0 1" damping="50"/>
      <joint name="rz" type="hinge" axis="0 0 1" damping="2"/>
      <inertial pos="0 0 0" mass="0.3" diaginertia="1e-3 1e-3 1e-3"/>
      <body name="plug" euler="180 0 0">{plug_geoms_xml(p)}</body>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="sx" kp="2e5"/>
    <position name="ay" joint="sy" kp="2e5"/>
    <position name="az" joint="sz" kp="{KZ}"/>
    <position name="arz" joint="rz" kp="500"/>
  </actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def run(p, s, dx=0.0, T=3.0):
    """Lower the plug onto the socket with offset dx along x; return depth and overlap."""
    m = build(p, s)
    d = mujoco.MjData(m)
    seated = SOCK_Z - 0.2                       # carrier z when the plug face is flush
    z0 = seated + p.seat_depth + 0.01           # longest tip 10 mm above the face
    d.qpos[:] = [dx, 0, z0, 0]
    d.ctrl[:] = d.qpos[:4]
    mujoco.mj_forward(m, d)
    n = int(T / m.opt.timestep)
    max_pen = 0.0
    for k in range(n):
        d.ctrl[2] = z0 + min(1.0, k / (0.6 * n)) * (seated - PUSH_PAST - z0)
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            max_pen = max(max_pen, -d.contact[i].dist)
    tip_depth = p.seat_depth - (d.qpos[2] - seated)
    return tip_depth, max_pen, -d.actuator_force[2]


@pytest.mark.parametrize('clr', CLEARANCES_M, ids=lambda c: f'{c * 1e3:.1f}mm')
@pytest.mark.parametrize('t', PLUG_TYPES)
def test_plug_socket_physics(t, clr):
    p = nominal_plug(t)
    s = SocketSpec(clearance=clr)
    a_dep, a_pen, a_f = run(p, s)
    e_dep, e_pen, _ = run(p, s, dx=clr / 2 + 0.00005)
    o_dep, o_pen, _ = run(p, s, dx=0.003)
    seat_ok = abs(a_dep - p.seat_depth) < 2e-4
    # A flat (box) tip landing 0.05 mm on the edge must be blocked. A round tip acts
    # like a chamfer and may slide the plug sideways into the hole, as a real one can.
    flat = all(pr.shape == 'box' for pr in p.prongs)
    edge_ok = (e_dep < p.seat_depth - 1e-3) if flat else True
    off_ok = o_dep < p.seat_depth - 1e-3
    print(f'{t:6s} clr {clr * 1e3:.1f} mm | aligned depth {a_dep * 1e3:5.2f}/{p.seat_depth * 1e3:5.2f} mm '
          f'| edge +0.05 mm depth {e_dep * 1e3:5.2f} | 3 mm off {o_dep * 1e3:5.2f} '
          f'| max overlap {max(a_pen, e_pen, o_pen) * 1e3:.3f} mm | push {a_f:.1f} N')
    assert seat_ok, f'aligned plug did not seat: depth {a_dep * 1e3:.2f} of {p.seat_depth * 1e3:.2f} mm'
    assert edge_ok, f'flat tip 0.05 mm on the hole edge seated: depth {e_dep * 1e3:.2f} mm'
    assert off_ok, f'plug 3 mm off the hole seated: depth {o_dep * 1e3:.2f} mm'
