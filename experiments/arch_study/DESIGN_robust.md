# Training with randomly varied whales: experiment design (written before training)

**English** | [繁體中文 (original)](DESIGN_robust.zh-TW.md)

**Question:** Networks that have only seen a whale with a fixed speed that never reverses lose heavily when the market changes a little. Does it help if the whale is different in every training episode?

**Training market:** the same as the original mixed market, one third each of noise / flow / strategic. Only the strategic third changes:
- Time between trades: drawn at random each episode from 2 to 8 time units (log-uniform; originally fixed at 3)
- Direction: in half of the episodes it reverses once, at a random time between 15 and 120

**Comparison:** 6 seeds each for MLP, GRU and TempT, against the same networks trained in the original mixed market (same seeds and amount of training). Also GRU + fixed penalty 0.15 and GRU + confidence-scaled penalty 0.3.

**Test markets (500 episodes per network and market, no retraining):**

| Kind | Markets |
|---|---|
| Original training markets | noise, flow, strategic (interval 3) |
| Within the new training range | interval 6, interval 2, reversal at time 75 |
| **Seen by neither kind of training** | stop at time 75, reversals at times 50 and 100, interval 1.25 |

**Main test:** Is average reward over the three unseen markets higher with random-whale training than with the original mixed training (seed as the unit, Welch t test and 95% confidence interval)?
**Cost to report as well:** how much less it earns in noise, flow and the original strategic market.
**Failure condition:** the confidence interval of the main difference includes 0.
