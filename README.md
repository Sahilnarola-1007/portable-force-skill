# Porting a Frozen Force Policy Across Cobots

**A locked interface contract for cross-embodiment insertion on position/velocity-commanded cobots**

Sahil Narola · Advanced Biomechatronics and Locomotion Laboratory, Carleton University · Supervisor: Prof. Mojtaba Ahmadi

This repository is the documentation entry point for the project. It contains no code. It lets a first-time reader understand the goal, the approach, what has been measured and what remains, in about fifteen minutes.

> **In one sentence:** a frozen force-control skill moves to a new robot arm without a single gradient step, because the robot lives below an explicit interface rather than inside the network weights. The policy file stays byte-identical across bodies, and its SHA-256 hash is published so anyone can check.

## Read in this order

| # | File | What it answers |
|---|---|---|
| 1 | [Title, abstract, goal and objectives](01_title_abstract_goal_objectives.md) | What is the claim, and what decides whether it holds? |
| 2 | [Motivation](02_motivation.md) | Why does this problem matter? |
| 3 | [Literature review](03_literature_review.md) | Where does this sit relative to existing work, and what gap does it fill? |
| 4 | [Methodology](04_methodology.md) | How is the system built? (block diagrams) |
| 5 | [Expected results and significance](05_expected_results_and_significance.md) | What is expected, why it matters, and what is not claimed |
| 6 | [Progress and remaining work](06_progress_and_remaining_work.md) | What is done and what comes next |

## Claim boundary

- **Architectural portability**, not hardware agnosticism.
- **Real validation on one arm** (Kinova Gen3 7-DOF). Cross-body evidence is primarily in simulation.
- Every target arm requires an **external six-axis force/torque sensor**. This is a stated precondition.
- The safety filter is **engineered clipping with counted interventions**, not a formal certificate.

## Code

The robot-specific adapter is released as **[kinova-adapter](https://github.com/Sahilnarola-1007/kinova-adapter)** (v1.0, Apache-2.0). It contains the 1 kHz control loop, the MuJoCo model, the insertion environment and the hardware results. It builds and tests without the robot attached, and CI runs on every push. See [§5 of the progress file](06_progress_and_remaining_work.md#5-code) for how it maps to the architecture.

## Status

The adapter is built, released and validated in contact on the real Gen3: a 5 N hold at 4.999 ± 0.128 N and a 5 N wipe at 4.976 ± 0.443 N. The insertion environment is built. Policy training, the real-arm insertion campaign and the portability study are next. No trained policy exists yet. Target venue: IEEE RA-L.
