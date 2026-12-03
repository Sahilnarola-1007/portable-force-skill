# Methodology

The system has three layers. Every component belongs to exactly one layer, and the layer decides what it is allowed to know.

| Layer | Runs at | Knows about the robot? | Contents |
|---|---|---|---|
| **Above the contract** | per episode | No | Socket pose source (a taught pose in v1; camera perception later) |
| **The contract: frozen policy** | ~30 Hz | **No, by construction** | SAC policy trained in MuJoCo, exported to ONNX, never modified after training |
| **Below the contract: adapter** | 1 kHz | Yes, everything robot-specific lives here | Forward kinematics, F/T gravity compensation, phase detector, task frame, safety filter, admittance reflex, damped-least-squares IK, Kinova low-level interface |

The adapter is implemented and released as [kinova-adapter](https://github.com/Sahilnarola-1007/kinova-adapter). The same compiled control chain runs on the real arm and inside the MuJoCo environment.

Colour key used in the diagrams: red = hardware and sensors, teal = adapter (robot-specific), purple = policy side (portable bytes), grey = infrastructure and offline.

---

## 1. System overview

Two sensors feed the loop: Gen3 joint feedback at 1 kHz (Kortex BaseCyclic) and the MAE FTSE-70-150-E-2 six-axis F/T sensor at 1 kHz. Pressing on the tool reads as **negative Fz** in the tool frame.

```mermaid
flowchart TB
    classDef hw fill:#f8d7d3,stroke:#c0392b,color:#000
    classDef adapter fill:#cfe8e6,stroke:#1a7f78,color:#000
    classDef policy fill:#e4d6f0,stroke:#7d3c98,color:#000
    classDef infra fill:#e8e8e8,stroke:#666,color:#000

    subgraph HW[Hardware]
        G3[Kinova Gen3 7-DOF<br/>BaseCyclic 1 kHz: joint angles]:::hw
        FT[MAE 6-axis F/T, 1 kHz<br/>tool frame, negative Fz on contact]:::hw
        SP[Socket pose<br/>taught pose in v1]:::hw
    end

    subgraph AD[Adapter: robot-specific, 1 kHz]
        FK[Forward kinematics<br/>tool pose in base frame]:::adapter
        GC[Gravity compensation<br/>tool mass and bias removed, tool frame]:::adapter
        TF[Task frame<br/>from the socket pose, frozen on first contact]:::adapter
        PD[Phase detector<br/>APPROACH, CONTACT, INSERT, SEATED]:::adapter
        OB[Observation builder, 30 Hz<br/>39 elements, fixed physical scales]:::adapter
    end

    CONTRACT{{Locked interface contract<br/>nothing robot-specific crosses this line}}:::infra

    POL[Frozen SAC policy, ONNX, ~30 Hz<br/>action: f_des, vx, vy, wx, wy, wz<br/>never outputs vz]:::policy

    CC[Control cycle, 1 kHz<br/>reflex, safety filter, DLS IK<br/>joint position command]:::adapter

    G3 --> FK
    FT --> GC
    SP --> TF
    FK --> OB
    GC --> OB
    TF --> OB
    GC --> PD --> OB
    OB --> CONTRACT --> POL --> CC --> G3
    GC --> CC
    FK --> CC
```

Two loops close: joint state and wrench return to the adapter every 1 ms, and the observation returns to the policy about every 33 ms. **Compliance comes from the reflex, not from the arm.** The Gen3 is driven through its joint position interface.

---

## 2. The locked interface contract

```mermaid
flowchart LR
    classDef tool fill:#fde2c8,stroke:#d35400,color:#000
    classDef task fill:#d6eaf8,stroke:#2874a6,color:#000
    classDef meta fill:#e8e8e8,stroke:#666,color:#000
    classDef policy fill:#e4d6f0,stroke:#7d3c98,color:#000
    classDef none fill:#fff,stroke:#999,stroke-dasharray:4 4,color:#555

    subgraph OBS[OBSERVATION: measured, 39 elements]
        W[Wrench, 3 samples per policy step · 18<br/>gravity-compensated, tool frame, N and N·m]:::tool
        P[Tool-tip position · 3<br/>task frame, m]:::task
        R[Orientation, 6D · 6<br/>first two columns of R_task_tool]:::task
        V[Tool twist · 6<br/>task frame, m/s and rad/s]:::task
        PH[Phase one-hot · 4]:::meta
        FE[Last f_des and force error · 2<br/>N]:::tool
    end

    POL[Frozen policy<br/>SAC to ONNX, ~30 Hz]:::policy

    subgraph ACT[ACTION: policy output, 6 elements]
        FN[f_des · 1<br/>desired force on the contact normal, N]:::tool
        VT[vx, vy · 2<br/>tangential velocity, task frame, m/s]:::task
        OM[wx, wy, wz · 3<br/>angular velocity, task frame, rad/s]:::task
        VZ[vz · 0<br/>no channel: the reflex produces it]:::none
    end

    W --> POL
    P --> POL
    R --> POL
    V --> POL
    PH --> POL
    FE --> POL
    POL --> FN
    POL --> VT
    POL --> OM
```

**Hard axis partition.** The contact-normal axis is force-controlled and every other axis is motion-controlled. Commanding force and velocity on the same axis is not only discouraged, it cannot be expressed, because vz has no channel.

**Excluded on purpose:** joint angles, joint velocities, joint torques, motor currents and manipulability. All are robot-specific and stay below the contract. Their absence is what lets the same policy bytes run on a different kinematic chain.

**Orientation** is observed as the first two columns of R_task_tool = R_base_taskᵀ · R_base_tool, with R_base_tool from forward kinematics of the measured joints. Because the action commands angular velocity, no rotation is ever reconstructed from these columns and no orthogonalisation step exists in the loop.

**Normalisation** uses fixed physical scales set before training, not running statistics, so the scaling cannot drift between training and deployment.

---

## 3. The 1 kHz control cycle

The same compiled `ControlCycle` runs on the real arm and in simulation. It has no clock and no I/O of its own; the runner calls it once per millisecond.

```mermaid
flowchart TB
    classDef hw fill:#f8d7d3,stroke:#c0392b,color:#000
    classDef adapter fill:#cfe8e6,stroke:#1a7f78,color:#000
    classDef policy fill:#e4d6f0,stroke:#7d3c98,color:#000

    A[Latest policy action<br/>held for 33 cycles]:::policy
    S1[Site 1 · force limit<br/>clip f_des]:::adapter
    Q[Measured joint angles]:::hw
    FT[Gravity-compensated wrench<br/>tool frame]:::adapter
    FK[Forward kinematics<br/>tool rotation and position]:::adapter
    PN[Project force on the task normal<br/>f_n, positive when pressing]:::adapter
    RX[Admittance reflex<br/>vz from f_des and f_n<br/>approach: vz = kp · f_des before contact]:::adapter
    TW[Assemble task twist<br/>vx, vy, vz, wx, wy, wz]:::adapter
    S2[Site 2a · speed limits<br/>task frame, vz excluded]:::adapter
    ROT[Rotate twist<br/>task frame to base frame]:::adapter
    S2B[Site 2b · workspace box<br/>base frame]:::adapter
    IK[DLS differential IK<br/>LDLᵀ solve of JJᵀ + λ²I, λ = 0.01]:::adapter
    S3[Site 3 · joint limits<br/>uniform joint-rate scaling, position refusal]:::adapter
    INT[Commanded-anchor integration<br/>q_send = q_send_prev + q̇ · dt]:::adapter
    OUT[Joint position command<br/>Kortex low-level servoing, 1 kHz]:::hw
    IC[Intervention counter<br/>every site logs; target 0]:::adapter

    A --> S1 --> RX
    Q --> FK --> PN
    FT --> PN --> RX
    RX --> TW --> S2 --> ROT --> S2B --> IK --> S3 --> INT --> OUT
    FK --> IK
    S1 -.-> IC
    S2 -.-> IC
    S2B -.-> IC
    S3 -.-> IC
```

**Why the design looks like this**

- **Uniform scaling, not per-joint clipping,** at Site 3. Clipping joints one by one would rotate the Cartesian direction of motion; scaling the whole vector preserves it.
- **vz is excluded from the speed limits** so the force-controlled axis has exactly one limiter, the reflex's own clamp, not two in series.
- **Speed limits act in the task frame and the workspace box in the base frame.** Each check runs in the frame where its bound is defined, which keeps both exact for any task-frame tilt.
- **Commanded-anchor integration.** Anchoring the command to the measured position instead leaked 96.5 % of a commanded joint motion on hardware ([kinova-servo-gain](https://github.com/Sahilnarola-1007/kinova-servo-gain)). The fix was a change of interface semantics, not of gains.
- **Hold on failure.** If the IK solve fails or produces a non-finite value, the previous joint target is re-sent, so the arm stops instead of jumping.
- **Overload.** Above 40 N on the normal the loop unloads for the rest of the run.

**Measured** (sources and conditions for every number are in the kinova-adapter README)

| Quantity | Value | Where |
|---|---|---|
| 5 N hold, rigid surface | f_n 4.999 ± 0.128 N, 100 % in contact | Real Gen3 |
| 5 N wipe, rigid surface | f_n 4.976 ± 0.443 N, 100 % in contact | Real Gen3 |
| Safety filter interventions, aborts | 0 and 0 across the hardware hold and wipe runs | Real Gen3 |
| Whole control chain, compute only | p50 9.1 to 9.5 µs, p99.9 26 to 39 µs, budget 1000 µs | Real Gen3 |
| DLS IK solve | mean 1.90 µs, p99.9 3.04 µs (N = 10⁶) | Lab PC |
| Safety filter, one full cycle | p99.9 ≤ 40 ns | Lab PC |
| FK against MuJoCo | worst 0.47 mm over 222 poses | Simulation |
| Reflex robustness sweep | 20 of 20 stiffness and gain cells converge | Simulation |

The hardware runs used λ = 0.05 and a scripted constant force command, not a policy. The current value is λ = 0.01; the hardware hold at 0.01 is still to be repeated.

---

## 4. Training and the portability test

```mermaid
flowchart LR
    classDef infra fill:#e8e8e8,stroke:#666,color:#000
    classDef policy fill:#e4d6f0,stroke:#7d3c98,color:#000
    classDef adapter fill:#cfe8e6,stroke:#1a7f78,color:#000
    classDef hw fill:#f8d7d3,stroke:#c0392b,color:#000

    ENV[MuJoCo 3.15.0 insertion environment<br/>Gen3 model, F/T sensor, procedural plugs and sockets<br/>same compiled control chain at 1 kHz]:::infra
    DR[Randomisation per episode<br/>plug type and size, clearance 0.5 to 1.5 mm,<br/>contact stiffness, reflex gain,<br/>task-frame error ±3 mm and ±3°, tool offset ±1 mm]:::infra
    SAC[SAC, Stable-Baselines3, 3 seeds<br/>contract observation and action only]:::policy
    ONNX[ONNX export + manifest<br/>observation layout, scales, safety bounds,<br/>success criterion, SHA-256 of the ONNX]:::policy
    CONF[Conformance test<br/>identical observation encoding in sim and on hardware]:::infra
    K7[Kinova Gen3 7-DOF<br/>real hardware campaign]:::hw
    UT[Untuned-adapter series<br/>tests the vz hypothesis]:::adapter
    ARM2[Ported adapters<br/>Gen3 6-DOF first, in simulation]:::adapter

    ENV --> SAC
    DR --> SAC
    SAC --> ONNX --> CONF
    CONF --> K7
    CONF --> UT
    CONF --> ARM2
```

**The same code path in simulation.** The reflex, the safety filter and the IK run inside the environment through a Python binding of the C++ chain, stepped at their real 1 kHz rate, not once per policy step.

**Randomising the reflex gain is what carries the portability claim.** Randomising only the task (stiffness, geometry, pose error) would give a policy robust to the task and fragile to the arm. The reflex gain is drawn from the range measured stable on hardware.

**Reward.** Potential-based progress toward the seated pose, force tracking once in contact, penalties for peak force, jamming wrench, action roughness and time, and terminal rewards for success and for safety aborts. Success means the plug is seated to within 1 mm of full depth and held for 0.2 s.

**The working hypothesis.** Descent rate along the contact normal is the action channel most tightly coupled to arm mass, joint friction and servo bandwidth. Removing it from the action space, so the reflex owns vz, is what is expected to let the skill cross bodies. The untuned-adapter series tests this.

**Porting procedure, five steps per new body:** implement forward kinematics and differential IK for the new chain, define the task frame, tune the reflex gain, calibrate the F/T mounting and confirm the sign convention, and set the safety bounds. Normalisation scales are not re-tuned; they are copied from the manifest. Person-hours per port are logged as a reported metric.

---

## 5. Task frame and contact phases

```mermaid
flowchart TB
    classDef hw fill:#f8d7d3,stroke:#c0392b,color:#000
    classDef adapter fill:#cfe8e6,stroke:#1a7f78,color:#000
    classDef infra fill:#e8e8e8,stroke:#666,color:#000

    SP[Socket pose<br/>taught pose in v1, camera estimate later]:::hw
    TFB[Task frame<br/>z along the insertion axis, anchored at the socket]:::adapter
    W[Wrench and insertion depth]:::adapter
    PD[Phase detector<br/>APPROACH, CONTACT, INSERT, SEATED]:::adapter
    FR[Freeze<br/>task frame fixed when APPROACH turns into CONTACT]:::adapter
    OBS[Observation<br/>position, orientation, twist in task frame,<br/>phase one-hot]:::infra

    SP --> TFB --> FR --> OBS
    W --> PD --> FR
    PD --> OBS
```

**Why the frame is frozen.** A pose estimate jitters. Without the freeze, that jitter would appear in the observation as motion of the tool and would rotate the commanded tangential velocity, so the search would chase the frame instead of the socket.

**Socket pose in v1.** The socket pose is taught. Training adds a random task-frame error of ±3 mm and ±3° so the policy learns to tolerate estimate error. Camera perception is deferred until after v1. Because it sits above the contract and its only output is the task frame, it can replace the taught pose without any change to the policy.

**Known limitation.** The frozen frame rules out curved-surface tasks where the contact normal moves during contact, such as polishing or medical scanning. These are named as follow-on work.

---

## 6. Experimental plan

- **Task:** plug insertion at 0.5 to 1.5 mm clearance. In simulation the plugs are procedural and their type and size are randomised. On hardware a real connector is held by a 3D-printed fixture. Success is geometric, so it scores the same way in simulation and on hardware.
- **Primary figure:** insertion success rate with a Wilson interval against robot body, real Gen3 leftmost. Three series: frozen policy with a tuned adapter, frozen policy with an untuned adapter, and a baseline retrained per body. Simulated and real bodies use distinct markers.
- **Baselines:** a position-only policy with passive compliance, a hand-tuned PI force controller, the same policy without the safety filter, and a single-rate baseline with no separate fast layer.
- **Ablations:** remove force from the observation, remove the reflex, remove the safety filter, and sweep the policy rate.
- **Rigor:** at least 100 hardware trials per condition that carries the primary claim and at least 200 in simulation, set by the 15-point margin. Failures are classified (missed entry, jam, stagnation, safety abort, timeout), not just counted. At least 3 seeds per policy, with the spread reported.
