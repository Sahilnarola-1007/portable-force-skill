"""The reward's progress potential, potential(), on hand-placed tip poses. Needs no body.

See test_potential.md for what each test proves and what it does not.
"""

import math

import pytest

from portable_force_skill.envs.insertion import PHI_DEPTH_M, PHI_LATERAL_M, potential

# A plug's seat depth [m]; the potential does not depend on the plug type.
SEAT_M = 0.0104


def test_seated_on_axis_is_zero():
    # On the socket axis, exactly at the seat: nothing left to gain.
    assert potential((0.0, 0.0, SEAT_M), SEAT_M) == 0.0


def test_one_mm_sideways():
    # 1 mm off the axis at the seat depth: one tenth of a unit.
    assert potential((0.001, 0.0, SEAT_M), SEAT_M) == pytest.approx(-0.1, abs=1e-12)
    # The lateral term uses the distance from the axis, so the direction does not matter.
    d = 0.001 / math.sqrt(2.0)
    assert potential((d, -d, SEAT_M), SEAT_M) == pytest.approx(-0.1, abs=1e-12)


def test_ten_mm_above_seat():
    # On the axis, 10 mm short of the seat: also one tenth of a unit.
    assert potential((0.0, 0.0, SEAT_M - 0.010), SEAT_M) == pytest.approx(-0.1, abs=1e-12)


def test_terms_add():
    # Sideways and short of the seat at once: the two terms add, they are not combined into
    # one length (a combined length would give about -0.141 here, not -0.2).
    phi = potential((0.001, 0.0, SEAT_M - 0.010), SEAT_M)
    assert phi == pytest.approx(-0.2, abs=1e-12)
    # A general pose against the formula written out.
    x, y, depth = 0.0023, -0.0041, -0.0350
    expected = -(math.hypot(x, y) / PHI_LATERAL_M + (SEAT_M - depth) / PHI_DEPTH_M)
    assert potential((x, y, depth), SEAT_M) == pytest.approx(expected, rel=1e-12)
