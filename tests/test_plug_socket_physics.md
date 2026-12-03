# test_plug_socket_physics — what the test checks, in plain words

File: `tests/test_plug_socket_physics.py`
Run with: `python3 -m pytest tests/test_plug_socket_physics.py` (needs `mujoco`; no body)

## Why this test exists

`portable_force_skill.tasks.plug_socket` builds every plug and socket from boxes and capsules, because MuJoCo
collides each geom as a convex shape and a socket cannot be one mesh with holes. A socket
built that way can fail in ways that look like a policy problem later: a hole too tight to
seat, a hole edge the plug slides through, or contacts that sink deep enough to fake a seat.
This test checks the geometry and the contact settings on their own, with no arm, so a
failure here points at the plug/socket and nothing else.

## Setup

- One case per plug type (`nema3`, `nema2`, `rect1`, `round1`) and clearance (0.5, 1.0,
  1.5 mm): 12 cases. Each uses the type's mid-range plug (`nominal_plug`), not a random one.
- The socket is fixed in the world, face at z = 0.10 m, insertion axis pointing down.
- The plug hangs from a carrier on x, y, z slides and a z hinge, each driven by a position
  servo. Sideways (x, y) the servo is very stiff, so the plug cannot drift into a hole by
  itself; along z it is 2000 N/m.
- The z target ramps from 10 mm above the socket face to 2.5 mm past the seated height over
  1.8 s, then holds until 3 s. That pushes with about 5 N plus the carrier and plug weight.
- Contact settings: `condim 3`, friction 0.4,
  `solref "0.002 1"`, `solimp "0.95 0.99 0.0005"`, timestep 1 ms.

## What each case runs and checks

Each case runs three insertions and reports the deepest contact overlap of all three.

| Run | Plug offset along x | Pass when |
|---|---|---|
| Aligned | 0 | The longest prong ends within 0.2 mm of its full seat depth |
| Edge | half the clearance + 0.05 mm, so every prong overhangs its hole edge by 0.05 mm | A flat-tipped plug stays more than 1 mm short of seated. A plug with a round prong passes either way |
| 3 mm off | 3 mm | The plug stays more than 1 mm short of seated |

- **Why the round tip is exempt from the edge check:** a round prong acts like a chamfer and
  can slide the plug sideways into the hole, as a real one can. `round1` does that here;
  `nema3`'s round ground pin counts too, so `nema3` is exempt as well.
- **Overlap** is printed, not gated. It is the number to compare against the clearance: an
  overlap close to the clearance would mean a seat is partly fake.

The printed line per case (shown with `pytest -s`) gives all three depths, the overlap and
the push force.

## If it fails

- **Aligned fails:** a hole is smaller than its prong, the socket is too shallow, or the hole
  layout no longer matches the prong layout.
- **Edge fails:** a flat prong slid through a hole edge, so the contact is too soft or a hole
  is wider than the clearance says.
- **3 mm off fails:** the face plate has a gap where it should be solid.
