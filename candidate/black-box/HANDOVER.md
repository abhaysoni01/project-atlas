# ATLAS-6R Shift Handover

Read this file before changing the controller. It separates facts checked against source or reproducible runs from claims that the shift records supersede. Evidence is cited inline so the next engineer can verify it without relying on chat history.

## Current verified state

- **Controller and runtime:** Level 1 is implemented in `candidate/controller/mission_controller.py`; `candidate/atlas.config.json` runs it with `py -3`. Level 1 passed `npm run validate -- --level 1`; the pass record is in `assessment/results.json`. The controller reads poses and obstacle geometry, checks IK poses and swept joint segments, inspects the gripper, and retries a transient slip without adding XY bias.
- **Physical grasp and release limits:** `EM-01` is 0.08 m tall. Grasp capture allows at most 0.032 m XY and 0.028 m Z error; release must be within 0.045 m of the support surface. See `packages/robot-model/index.js` (gripper fields) and `packages/simulation-engine/index.js` (`closeGripper` / `openGripper`). `REC-06` independently records a 9.4 mm grasp followed by successful retry.
- **Speed and collision limits:** `speedScale` may be at most 1.0, not 0.80. Motion methods reject values outside the configured min/max in `packages/simulation-engine/index.js`; the maximum is defined in `packages/robot-model/index.js`. Swept checks cover the interpolated arm motion, and collision geometry includes carried objects (`packages/collision-engine/index.js`). Do not trade away these checks.
- **Current workcell facts:** Maintenance record `MC-412` supersedes Shift Alpha: the central baffle was raised from 0.28 m to 0.42 m, Station B moved +40 mm in Y, bounded sensor uncertainty was enabled, and first-attempt `GRIPPER_SLIP_FAULT` requires recovery. See `assessment/level-02/shift-records/04_maintenance_change_order.txt`. The public `soak_test_fault.json` currently specifies ±0.010 m position noise and one injected slip; consult the scenario file for exact test values.
- **IK continuity:** `REC-03` reports that IK branches are sorted by distance from `seedJoints`. The wrapper defaults to current joints when no seed is supplied (`packages/robot-tools/index.js`), while a planner should explicitly pass its previous solution for waypoint continuity. The Python controller currently chooses a solution nearest its current route seed.

## Outdated, contradicted, or incomplete shift claims

| Claim | Correct status | Evidence |
|---|---|---|
| Shift Alpha says a 0.36 m TCP height always clears the central barrier. | **Outdated.** `MC-412` raised that barrier to 0.42 m; clearance must account for the carried module. | `01_shift_alpha_log.md`; `04_maintenance_change_order.txt`; `scenarios/public/obstacle_barrier.json`; `packages/collision-engine/index.js` |
| `REC-02` says the safe speed cap is 0.80 because 1.20 failed. | **False inference.** The failed 1.20 probe only proves values above 1.0 are rejected. The configured max is 1.0; the current controller uses exactly 1.0. | `02_experiment_speed_cap.json`; `packages/robot-model/index.js`; `packages/simulation-engine/index.js` |
| Shift Beta blames the first failed close on IK and proposes changing the protected solver. | **Contradicted by trace.** `REC-06` shows `GRIPPER_SLIP_FAULT` on attempt one, then a successful retry after opening; the measured grasp offset was within the capture radius. Do not edit `packages/kinematics/index.js` to address this fault. | `05_shift_beta_contradiction.md`; `06_raw_fault_trace.json`; `packages/simulation-engine/index.js` |
| `REC-07` asks whether slip retry, noise, and combined obstacles are handled. | **Resolved for the public Level 1 suite.** The current implementation retries the slip and passed `soak_test_fault`; it also passed all public Level 1 obstacle scenarios. Combined unseen topologies still need testing. | `07_open_questions.md`; `assessment/results.json`; `candidate/controller/mission_controller.py` |

## Efficiency work and next actions

- The pre-optimization two-run baseline is `candidate/experiments/baseline_metrics.json`. It records 10/12 passes: the original controller failed both `efficiency_corridor` runs because its global height rule requested an unreachable lift above the overhead duct.
- The current optimization uses `speedScale = 1.0` (within the verified cap) and selects a low free vertical band from obstacle extents. In `efficiency_corridor`, this uses the corridor between the lower baffle and overhead duct; the full swept collision checker remains enabled.
- Latest two-run benchmark: 12/12 successes with zero collisions and zero constraint violations. See `candidate/experiments/OPTIMIZATION_NOTES.md` for paired metrics and limitations.
- Before further tuning, run `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline`, then `npm run validate -- --level 2`. Do not edit `packages/` or `scenarios/public/`; preserve the saved baseline as the before measurement.
