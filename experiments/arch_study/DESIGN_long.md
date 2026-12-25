# Ten times the training: experiment design (written before training)

**English** | [繁體中文 (original)](DESIGN_long.zh-TW.md)

**Questions:**
1. If we keep the current training settings and only train 10 times longer, do the networks earn more without more risk?
2. After enough training, are there still differences between the MLP, the GRU and the Transformer that sees the history (TempT)?

| | 1x | 10x |
|---|---|---|
| Training rounds | 200 | 2,000 |
| Episodes per round | 129 | 129 |
| Total episodes | 25,800 | 258,000 |
| Exploration noise | falls linearly from 1 to 0.32 | the same, stretched over the whole training |

**Common settings:** mixed market (one third each of noise / flow / strategic), seeds 12 to 17, lambda 1, unchanged batch size, constant learning rate 5e-4, 3,984 new test episodes per network. The 1x results of the MLP and GRU are the `now` runs of [DESIGN_tricks.md](DESIGN_tricks.md); the 1x runs of TempT are added here.

**Test 1 (each network separately):** 10x against 1x, t test paired by seed, Holm correction over the three networks. **Success needs both:**
- higher average reward, with corrected p < 0.05
- the average of the worst 5% of episodes is not more than 0.05 (1 point) worse than at 1x, and not significantly worse (p < 0.05)

**Test 2:** after 10x training, the differences in average reward GRU - MLP, TempT - MLP and TempT - GRU (Welch t test, Holm correction).
- corrected p < 0.05: there is a difference
- 95% confidence interval entirely within -0.05 to +0.05 (plus or minus 1 point): the difference can be said to have disappeared
- otherwise: no conclusion. "Not significant" does not mean "the same"

**Also to report:** results in each of the three markets, performance when the whale stops / reverses / speeds up (`stress.py`), and whether the learning curves are still rising at the end.

**Speed:** the three markets run together in one combined simulator (`mixsim.py`). Random numbers are used in the same order as before, and results must match the old simulator exactly (`checks/check_long.py`).

---

## Results (added after training; the design above was not changed)

All 6 seeds finished, in about 3 hours 50 minutes.

**Test 1: none of the three networks passes.** Average reward rises, but so does risk.

| | Average reward, 1x → 10x | Holm p | Average of worst 5%, 1x → 10x | p | Pass |
|---|---|---|---|---|---|
| MLP | 0.993 → 1.299 | < 0.001 | -0.61 → -1.06 | 0.002 | no |
| GRU | 1.014 → 1.377 | < 0.001 | -0.66 → -1.14 | 0.001 | no |
| TempT | 0.998 → 1.192 | 0.016 | -0.80 → -1.41 | 0.001 | no |

**Test 2: the differences did not disappear.** At 1x the three networks cannot be told apart. After 10x:

| | Difference in average reward [95% CI] | Holm p |
|---|---|---|
| GRU - MLP | +0.077 [+0.005, +0.149] | 0.039 |
| TempT - MLP | -0.107 [-0.187, -0.027] | 0.032 |
| TempT - GRU | -0.184 [-0.277, -0.092] | 0.004 |

**The rest is exploratory (`why_long.py`, not corrected for the number of comparisons):**

- **Larger positions:** the average position grows from 3.3 to 5.3 lots for the MLP, 3.7 to 6.0 for the GRU and 4.0 to 5.7 for TempT.
- **The extra profit comes mainly from holding positions with the whale:** in strategic episodes, profit from price moves while holding goes from +2 to +12 points per episode for the MLP and from +6 to +19 for the GRU. Spread and maker rebates also grow, but less.
- **Average divided by standard deviation does not improve:** MLP 1.43 → 1.36 (p = 0.19), GRU 1.45 → 1.38 (p = 0.07), TempT 1.38 → 1.18 (p = 0.04).
- **Larger losses when the whale reverses midway:** average reward MLP -0.66 → -1.50, GRU -0.91 → -2.58, TempT -0.94 → -1.95.
- **Learning curves:** none of the three networks rises significantly in the last tenth of training. Two TempT seeds (16 and 17) fall in the last 20%. The constant learning rate may be the cause, but this was not tested.

**Limitation:** the finding that TempT is worse applies only to this setup (10 decisions per episode, constant learning rate, no separate tuning for it).
