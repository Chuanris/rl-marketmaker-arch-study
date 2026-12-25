# Two tricks for less noisy training: experiment design (written before training)

**English** | [繁體中文 (original)](DESIGN_tricks.zh-TW.md)

**Question:** Late in training, the update direction computed from each batch is almost pure noise (`checks/gradient_noise.py`). With the same total number of episodes, can either of the two methods below make the networks earn more?

| Group | GAE lambda | Episodes per update |
|---|---|---|
| `now` | 1 | always 129 |
| `lam` | 0.8 | always 129 |
| `grow` | 1 | 129 in the first half, 258 in rounds 100 to 149, 645 in rounds 150 to 199 |
| `both` | 0.8 | same as `grow` |

**Common settings:** mixed market (one third each of noise / flow / strategic), MLP and GRU, 200 x 129 = 25,800 episodes per group, seeds 12 to 17 (never used before), 3,984 new test episodes per network. The four groups of one seed share the same initial network and exploration random numbers. `grow` makes fewer updates (135, against 200 for `now`), which is the unavoidable cost of using the same amount of data.

**Main test:** for each seed, average the mean rewards of MLP and GRU, then a paired t test against `now` (6 seeds), with Holm correction over the three comparisons.
**Success:** corrected p < 0.05 and higher reward.
**Rule for choosing the settings:** the successful group with the highest average reward is used for the next step, training 10 times longer. If no group succeeds, keep `now`.
**Also to report:** the average of the worst 5% of episodes, results for MLP and GRU separately, and results in each of the three markets.

**Note:** these are results at 25,800 episodes. Noise may matter more in longer training, so the benefit of `grow` may not show here.

---

## Results (added after training; the design above was not changed)

| | `now` | `lam` | `grow` | `both` |
|---|---|---|---|---|
| Average reward (main) | 1.003 | 1.053, p = 0.003 | 0.972, p = 0.018 (worse) | 1.062, p = 0.007 |
| Average of worst 5%, MLP / GRU | -0.61 / -0.66 | -1.19 / -0.96 | -0.57 / -0.52 | -0.91 / -0.81 |
| Strategic episodes, MLP / GRU | 0.81 / 0.96 | 0.41 / 0.75 | 0.81 / 0.96 | 0.48 / 0.83 |

- **By the criteria set beforehand:** `lam` and `both` succeed, and the rule selects `both`.
- **Flaw in the criteria:** they look only at average reward and set no limit on risk. `both` earns 6% more on average, but losses in the worst 5% are 49% larger for the MLP and 23% larger for the GRU (p = 0.16 for the GRU).
- **Cause (`why_tricks.py`, exploratory):** networks trained with lambda 0.8 are more short-sighted. In the first three decisions they are, on average, positioned against the whale in the strategic market (MLP -2.4 lots, GRU -0.9 lots; `now` has -0.1 and +0.7).
- **Unseen whales (exploratory):** averaged over three markets, `both` earns 0.16 less (MLP, p = 0.07) and 0.09 less (GRU, p = 0.02).
- **Decision:** do not follow the rule and do not use `both`. This change was made after seeing the results and must be stated when reporting.
