# test_body_conformance

Checks that a body backend builds the observation `contract.py` specifies. It runs once per
body in `bodies.BODIES` and skips a body whose backend cannot be imported.

A body builds its observation itself, in physical units; the contract owns only the layout and
the fixed scales. Nothing else stops a body from putting a channel in the wrong slot, the wrong
frame or the wrong unit, so this test is what holds every body to one observation.

Setup: the nominal `nema3` plug at 1.5 mm clearance, the socket 35 mm below the body's settled
tip and aligned with the tool, no tool-offset error. The TRUE pose comes from the body's
privileged records.

| # | Test | Checks |
|---|---|---|
| 1 | `test_phase_names_and_timing_match_the_spec` | Phase names in one-hot order equal `PHASES`; policy period and wrench spacing equal the spec within 1e-12 s; `F_DES_MAX` is below the body's force cap |
| 2 | `test_reset_observation_layout_and_units` | Shape and finiteness; phase one-hot = APPROACH; zero twist and force channels; `POS` equals the simulator's tip in the GIVEN frame within 1 mm, z = −35 mm; `ROT6` = x and y columns of the identity within 1e-3; all wrench slots equal the reset reading |
| 3 | `test_step_wrench_slots_and_force_channels` | One step runs one policy period; the wrench slots equal the records at the period's last cycle and every spacing before it, oldest first, exactly; `FORCE` = (f_des, f_des − last f_n) exactly |
| 4 | `test_holding_still_reads_zero_twist` | With a zero command, linear and angular velocity stay below 1e-3 |
| 5 | `test_position_and_rotation_follow_the_given_frame` | With GIVEN rotated 0.3 rad about z and 0.1 rad about x from TRUE, `POS` and `ROT6` are expressed in GIVEN |
| 6 | `test_stop_callback_ends_the_step_after_that_cycle` | A stop callback returning True on its fifth call ends the step there, and the records are the ones it saw |

**Gates.** 1 mm and 1e-3 compare the body's own kinematics, with which it builds the
observation, against the simulator's tip, so they bound the kinematic model's disagreement,
not rounding.

**Does not prove.** That the wrench is in the TOOL frame with the right sign: the observation
copies the body's compensated reading, and its frame and sign are the body's own tests' job.
Nor anything about a body's behaviour in contact.
