# Progress and Remaining Work

Last updated: December 2026. Measured figures are from the real Kinova Gen3 or the lab PC unless marked as simulation. Sources and conditions for every number are in the [kinova-adapter](https://github.com/Sahilnarola-1007/kinova-adapter) README.

**Where the project stands:** the robot-specific adapter is built, released and validated in contact on the real arm. The insertion environment is built. Policy training is next, then the real-arm insertion campaign and the portability study.

## 1. Summary by stage

| Stage | What it delivers | Status |
|---|---|---|
| A. Problem definition and design | Goal proposal, objectives, interface contract, literature review, system diagrams | Done |
| B. Robot-specific adapter | 1 kHz loop, kinematics, admittance reflex, safety filter, gravity compensation, mock build | **Done.** Released as kinova-adapter v1.0, validated in contact on the real Gen3 |
| C. Contract-side infrastructure | Phase detector, task frame, observation builder, manifest, conformance test, log schema | **Partly done.** Phase detector, task-frame freeze and observation are built in simulation; the hardware observation builder, manifest and conformance test remain |
| D. Simulation and training | MuJoCo model, insertion environment, randomisation, reward, SAC training, ONNX export | **In progress.** Model, environment, randomisation and reward are built; training is next |
| E. Hardware validation | Frozen policy on the real Gen3, insertion campaign, baselines, policy-rate sweep | Not started |
| F. Portability study | Ported adapters, untuned-adapter series, ablations, primary figure | Not started |
| G. Write-up and release | Paper, figures, code release | **In progress.** Adapter released; paper draft started |

## 2. Completed work

**Hardware: Kinova Gen3 7-DOF**

| Item | Result |
|---|---|
| 1 kHz low-level loop with the full control chain | Own DLS IK, three-site safety filter and admittance reflex running at 1 kHz through Kortex low-level servoing |
| 5 N force hold on a rigid surface | f_n 4.999 ± 0.128 N, 100 % in contact |
| 5 N wipe on a rigid surface | f_n 4.976 ± 0.443 N, 100 % in contact |
| Safety | 0 safety-filter interventions, 0 aborts and no overload across the hold and wipe runs |
| Control chain compute | p50 9.1 to 9.5 µs per cycle against a 1000 µs budget |
| Command integration | Anchoring the command to the measured position leaked 96.5 % of a commanded motion; anchoring it to the previous command fixed it ([kinova-servo-gain](https://github.com/Sahilnarola-1007/kinova-servo-gain)) |
| Low-level servoing mode | Joint position commands chosen over joint velocity: in velocity mode a joint keeps moving when command packets stop, with no fault raised |
| Force sign convention | Pressing on the tool reads negative Fz in the tool frame |
| High-level interface limit | The Kortex high-level twist command takes about 73 ms per call, capping that path near 13 Hz; this is why the loop moved to 1 kHz low-level servoing |

**Off-robot and simulation**

| Item | Result |
|---|---|
| DLS IK solve | mean 1.90 µs, p99.9 3.04 µs (N = 10⁶) |
| Safety filter, one full cycle | p99.9 ≤ 40 ns |
| Gravity compensation | Model-based removal of tool weight and sensor bias, checked in simulation across seven tool orientations |
| MuJoCo model of the arm, F/T sensor and tool | Forward kinematics agrees with MuJoCo to 0.47 mm over 222 poses; simulated F/T reading matches the summed contact force to 0.29 % |
| Reflex robustness sweep (simulation) | 20 of 20 contact-stiffness and reflex-gain cells converge to the 5 N target |
| Insertion environment (simulation) | Gymnasium environment with procedural plugs and sockets, the 39-element contract observation, a four-phase detector, per-episode randomisation and the reward, running the same compiled control chain as the real arm |
| Build and test without the robot | Mock Kortex SDK; continuous integration builds and tests on every push |

## 3. Remaining work

| Order | Item | Delivers |
|---|---|---|
| 1 | Train the insertion policy with SAC, 3 seeds; export to ONNX with its manifest and SHA-256 hash | The frozen policy |
| 2 | Observation builder in C++ for the hardware loop, with an equivalence test against the simulation version; frozen log schema | Identical observation encoding in simulation and on hardware |
| 3 | Hardware readiness: repeat the force hold at the current IK damping, add the approach law and a retract after overload to the hardware runner, check the overload limit against the sensor rating, measure the real connector and fixture | A hardware loop that matches the simulation |
| 4 | Deploy the frozen policy on the real Gen3; insertion campaign of about 100 trials; baselines; policy-rate sweep | First insertion results, the O1 anchor and the O4 curve |
| 5 | Ported adapters, starting with the Gen3 6-DOF in simulation; untuned-adapter series; ablations; a second real body if lab access allows | The primary figure and the test of the vz hypothesis |
| 6 | Camera perception of the socket pose, replacing the taught pose | Removes the taught-pose assumption, after v1 |
| 7 | Write-up, figures, release of the policy and manifest, submission | Paper (target: IEEE RA-L) |

Under schedule pressure, objectives O1 and O2 are protected. The number of ported bodies is reduced before any baseline or ablation is cut, and hardware conditions are reduced before the number of trials within a condition, since a condition measured with too few trials cannot settle the claim.

## 4. Known gaps carried forward

- The hardware force results were taken at IK damping λ = 0.05 with a scripted force command. The current value is λ = 0.01, and no policy has run on hardware yet.
- The 40 N overload limit has not been checked against the F/T sensor's rated load.
- Cross-robot evaluation has not started.

## 5. Code

| Repository | Layer | Contents |
|---|---|---|
| [kinova-adapter](https://github.com/Sahilnarola-1007/kinova-adapter) | Adapter, simulation, training environment | `kinova_kinematics` (FK, Jacobian, DLS IK, safety filter), `kinova_lowlevel` (control cycle, gravity compensation, phase detector, 1 kHz hardware runner), `kinova_wrapper` (Kortex interface and mock SDK), `mae_sensor_driver` (F/T sensor node), `kinova_sim` (MuJoCo model), `kinova_py` (Python binding and insertion environment), plus the hardware results |
| [kinova-servo-gain](https://github.com/Sahilnarola-1007/kinova-servo-gain) | Supporting experiment | Single-joint servo experiment that established commanded-anchor integration |

The earlier per-component repositories are superseded by kinova-adapter.
