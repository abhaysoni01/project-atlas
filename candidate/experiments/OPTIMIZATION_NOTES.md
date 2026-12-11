# Level 2 Optimization Notes

## Baseline captured before changes

Command:

```text
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline
```

The saved record is `baseline_metrics.json`. It contains 10/12 passes: all five previously available scenarios passed twice, while `efficiency_corridor` failed 0/2. Diagnosis: the original single-height rule selected TCP z=0.90 m because it used the top of the overhead duct; from the home posture that target exceeded the 0.80 m wrist reach. The simulator rejected the initial lift as `UNREACHABLE_POSE` before the mission began.

## Change and hypothesis

The mission controller now uses `speedScale = 1.0`, the configured maximum in `packages/robot-model/index.js`, instead of 0.65. It also merges expanded vertical intervals for box obstacles and selects the lowest usable free band, which allows `efficiency_corridor` to route through the sensed gap between the lower baffle and overhead duct. This reduces joint motion and simulated move duration while addressing the newly exposed scenario. Swept pose/segment collision checks, the carried-module collision model, grasp verification, and slip retry remain enabled.

## Two-run before/after comparison

The apples-to-apples aggregate below covers the five scenarios that passed in the saved baseline. Values are per-run means across the two benchmark runs for each scenario.

| Metric | Before (5 scenarios) | After (same 5) | Change |
|---|---:|---:|---:|
| Simulated cycle time | 7.5133 s | 6.2440 s | 16.89% lower |
| Total joint movement | 13.0574 rad | 11.7699 rad | 9.86% lower |
| TCP path length | 2.8314 m | 2.5934 m | 8.41% lower |
| Command count | 10.80 | 10.80 | unchanged |

The baseline has no valid efficiency-corridor time because both baseline runs failed at the initial lift. After the change, `efficiency_corridor` passed 2/2 with mean sim time **8.0603 s**, 12.9671 rad total joint movement, 2.5426 m path length, and 13 commands. The full six-scenario run passed **12/12**, with zero collisions and zero constraint violations.

## Trade-off and evidence

Using the maximum allowed speed reduces cycle time but leaves less physical time for a real mechanism to respond; the simulator still enforces its swept collision checks and all configured speed limits. Selecting the lowest free height can also bring the arm closer to obstacle surfaces, so every candidate node and segment continues to be rejected if the collision checker reports contact. The minimum observed clearance in the Level 1 validator remained nonnegative; no collision or constraint violation was recorded in the Level 2 two-run benchmark. These results establish behavior for the six supplied scenarios, not every possible unseen obstacle layout.
