# Direction prediction + confidence-scaled inventory penalty: experiment design (written before training)

**English** | [繁體中文 (original)](DESIGN_belief.zh-TW.md)

**Hypothesis:** The networks lose big because they hold inventory before the direction is clear. If the penalty is heavy only when the network is unsure, smaller tail losses should cost less reward.

**Prediction:** The last layer of the original network gets one more output `u` (-1 to +1), which predicts how far the mid price will move from now until the last decision. The target is `clip(move / 3 ticks, -1, 1)`. The label uses only prices the network itself can see, not hidden information from the simulator.
**Penalty:** Each step costs `λ × (1 - u × inventory direction) × (inventory/20)²`. With no confidence it equals the fixed penalty; it is close to 0 when inventory follows a confident direction, and doubles when inventory goes against it.

| Group | Prediction output | Penalty | Purpose |
|---|---|---|---|
| base | no | none | baseline |
| aux | yes | none | does prediction alone help? |
| fix λ = 0.05, 0.15, 0.4 | yes | fixed | control: differs from adapt only in the penalty |
| adapt λ = 0.1, 0.3, 0.8 | yes | scaled by confidence | proposal |

**Conditions:** GRU; the three markets mixed (type not told) and strategic alone; 6 **new** seeds per group (6-11); evaluation always uses the true profit and loss without the penalty.

**Main test:** At equal average reward, is adapt's average of the worst 5% above the trade-off curve of fix (interpolated between the fix points)? The mixed market is the main case.
**Failure condition:** If the 95% confidence interval of the gap includes 0, the idea is treated as not shown to work.
