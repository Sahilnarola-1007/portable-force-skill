# Porting a Frozen Force Policy Across Cobots

[![CI](https://github.com/Sahilnarola-1007/portable-force-skill/actions/workflows/ci.yml/badge.svg)](https://github.com/Sahilnarola-1007/portable-force-skill/actions/workflows/ci.yml)

**A locked interface contract for cross-embodiment insertion on position/velocity-commanded cobots**

Sahil Narola · Advanced Biomechatronics and Locomotion Laboratory, Carleton University · Supervisor: Prof. Mojtaba Ahmadi

> **In one sentence:** a frozen force-control skill moves to a new robot arm without a single gradient step, because the robot lives below an explicit interface rather than inside the network weights. The policy file stays byte-identical across bodies, and its SHA-256 hash is published so anyone can check.

The goal, the claim and what decides whether it holds are in [Title, abstract, goal and objectives](01_title_abstract_goal_objectives.md).

## What this repository holds

The **policy side**: everything above the interface contract, the same for every robot.

| Part | Where | What it is |
|---|---|---|
| Contract | `src/portable_force_skill/contract.py` | Action (6) and observation (39) layout, phase names, policy period, the action map and the fixed observation scales, with where each number comes from |
| Task geometry | `src/portable_force_skill/tasks/plug_socket.py` | Procedural plugs and sockets (four connector types, dimensions drawn per episode), handed to a body as MJCF fragments, so every body inserts the same plug into the same socket |
| Insertion environment | `src/portable_force_skill/envs/insertion.py` | Gymnasium environment: episode randomisation (plug, clearance, start pose, task-frame error, tool-offset error), reward, success criterion, time limit |
| Body registry | `src/portable_force_skill/bodies.py` | Body name → backend; the only module that reaches robot code |
| Training and export | `scripts/train_sac.py` | SAC training; export not written yet |

Everything robot-specific sits below the contract, in a **body backend**. The first one is the
Kinova Gen3 7-DOF (`kinova_gen3_7dof`) in **[kinova-adapter](https://github.com/Sahilnarola-1007/kinova-adapter)**
(Apache-2.0): the 1 kHz control chain, the MuJoCo model, the per-episode scene and the
observation builder, plus the hardware results. A body builds the observation itself, in
physical units; this repository owns the layout and the scales, and its conformance test holds
every registered body to them. kinova-adapter never imports this package.

## Claim boundary

- **Architectural portability**, not hardware agnosticism.
- **Real validation on one arm** (Kinova Gen3 7-DOF). Cross-body evidence is primarily in simulation.
- Every target arm requires an **external six-axis force/torque sensor**. This is a stated precondition.
- The safety filter is **engineered clipping with counted interventions**, not a formal certificate.

## Tests

The contract and plug-physics tests need only this package, numpy and mujoco. Run them in a
shell where ROS is not sourced: ROS's `PYTHONPATH` loads a pytest plugin whose dependencies a
plain venv does not carry.

```bash
python3 -m pip install -e ".[test]"
python3 -m pytest
```

The body conformance and insertion environment tests run against the Kinova body. Build
kinova-adapter's mock tree (its README covers MuJoCo and the Python venv), then run with that
venv and the built `kinova_py` on the path:

```bash
KA=/path/to/kinova-adapter
PYTHONPATH=$KA/install/kinova_py/lib/python3.12/site-packages \
KINOVA_SIM_MODELS_DIR=$KA/install/kinova_sim/share/kinova_sim/models \
  ~/venvs/kinova_sim/bin/python3 -m pytest
```

Without kinova-adapter on the path those tests are skipped, not failed. The training stack
(torch, stable-baselines3, tensorboard) is pinned in `requirements-train.txt`.

## Status

The adapter is built, released and validated in contact on the real Gen3: a 5 N hold at 4.999 ± 0.128 N and a 5 N wipe at 4.976 ± 0.443 N. The insertion environment is built. Policy training, the real-arm insertion campaign and the portability study are next. No trained policy exists yet. Target venue: IEEE RA-L.

## License

Apache-2.0, see [LICENSE](LICENSE).
