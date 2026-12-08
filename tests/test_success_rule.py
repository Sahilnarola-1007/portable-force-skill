"""The per-cycle success rule, seat_condition, on hand-placed tip poses. Needs no body.

See test_success_rule.md for what each test proves and what it does not.
"""

import math

from portable_force_skill.envs.insertion import (SEAT_TOL_M, SUCCESS_FN_MIN_N,
                                                  SUCCESS_LATERAL_M, seat_condition)

# A plug's seat depth [m]. The value is the round1 plug of the seed-0 hack episode; the rule
# does not depend on the plug type.
SEAT_M = 0.0104
# A depth that passes the depth condition on its own: 0.4 mm past the seat.
DEEP_M = SEAT_M + 0.0004
# A force that passes the force condition on its own [N].
PRESS_N = 5.0


def test_hack_pose_is_not_success():
    # The end pose of the reward hack, measured in the seed-0 replay of the earlier run:
    # 120.9 mm and -39.4 mm sideways of the socket axis, below the face plane, no contact.
    tip = (0.1209, -0.0394, DEEP_M)
    assert not seat_condition(tip, 0.0, SEAT_M)


def test_deep_and_centred_without_force_is_not_success():
    # On the socket axis and deep enough, but pressing just under the minimum.
    tip = (0.0, 0.0, DEEP_M)
    assert not seat_condition(tip, SUCCESS_FN_MIN_N - 0.1, SEAT_M)


def test_deep_and_pressing_off_axis_is_not_success():
    # 2.5 mm from the axis, along the diagonal, so x and y are each only about 1.77 mm:
    # the rule must use the distance, not the two coordinates separately.
    r = 0.0025
    tip = (r / math.sqrt(2.0), r / math.sqrt(2.0), DEEP_M)
    assert abs(tip[0]) < SUCCESS_LATERAL_M and abs(tip[1]) < SUCCESS_LATERAL_M
    assert not seat_condition(tip, PRESS_N, SEAT_M)


def test_seated_pose_is_success():
    # Control case: all three conditions met, so the three failures above fail for the
    # reason each was built for. Also checked at the edge of each limit.
    assert seat_condition((0.0, 0.0, DEEP_M), PRESS_N, SEAT_M)
    assert seat_condition((SUCCESS_LATERAL_M, 0.0, SEAT_M - SEAT_TOL_M), SUCCESS_FN_MIN_N,
                          SEAT_M)


def test_nan_force_is_not_success():
    # A non-finite force reading never counts as pressing.
    assert not seat_condition((0.0, 0.0, DEEP_M), float('nan'), SEAT_M)
