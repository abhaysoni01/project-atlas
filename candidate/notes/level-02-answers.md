# Level 2 Engineering Answers

1. **Black Box Design**: I chose a persistent Markdown handover in `candidate/black-box/HANDOVER.md`. It separates verified facts from outdated or contradicted claims, cites the source records and simulator files, and ends with the current controller state and commands for the next engineer.

2. **Contradictions Caught**: Shift Alpha's 0.36 m clearance became obsolete when MC-412 raised the central baffle to 0.42 m; the public scenario JSON confirms the current geometry. REC-02's 0.80 speed cap is a false conclusion from a rejected 1.20 probe: `packages/robot-model/index.js` and `packages/simulation-engine/index.js` set and enforce a 1.0 maximum. REC-06 also shows the first close failed from `GRIPPER_SLIP_FAULT`, not IK error.

3. **Optimization Hypothesis & Result**: The pre-change two-run baseline passed 10/12 because the single global safe height made `efficiency_corridor` request an unreachable 0.90 m lift. I raised the controller speed from 0.65 to the allowed 1.0 and selected the lowest usable vertical gap derived from box obstacle extents; the five baseline-passing scenarios improved from 7.5133 s to 6.2440 s average cycle time (16.89% lower), while the new corridor scenario now passes 2/2 at 8.0603 s.

4. **Trade-Offs & Continuity**: Higher commanded speed reduces simulated cycle time, and lower travel heights can reduce obstacle clearance, so swept collision checks and the load model remain active for every candidate path. The handover gives a fresh reader the verified limits, corrected shift claims, current file locations, benchmark outcome, and next validation command; I reviewed it for those answers but did not run a separate user study.
