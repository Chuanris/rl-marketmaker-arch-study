# MLP, GRU and Transformer for market making: architecture study

**English** | [繁體中文](README.zh-TW.md)

**Question:** Is a Transformer better than an MLP, and if so, when?

**Answer:** Switching to a Transformer does not help by itself. Remembering earlier decisions helps only when a large one-directional trader (a "whale") is in the market, and a GRU is enough.

The full report is [REPORT.md](../../REPORT.md) ([PDF](../../REPORT.pdf)). Tables with every number are in [RESULTS.md](RESULTS.md).

![Average profit of each network compared with the MLP](../../figures/report_memory.png)

*Average profit per episode compared with the MLP, in points (one point is one lot gaining one price tick). Right of the line is better than the MLP. Black: both versions together (6 seeds, 95% confidence interval). Blue: NumPy version. Orange: PyTorch version.*

> "Reward" below is the number the programs print. Multiply it by 20 to get the points used in the figures and the report. For example, 1.29 is about 26 points.

## The four main networks

![What each network can see when it decides its orders](../../figures/report_models.png)

*Blue boxes are the moments each network can see. From left to right they are `MLP`, `PoolT`, `GRU` and `TempT` below. The report calls `PoolT` the Snapshot Transformer and `TempT` the Temporal Transformer.*

## Findings

### Which network is better

1. **A Transformer that sees only the current order book (`PoolT`, the project's original design) does not beat the MLP.** In the NumPy version there is no significant difference in any of the three markets, under either the corrected or the original rules. With both versions together, it earns 0.16 less in the strategic market (p = 0.01, exploratory, uncorrected). So it is "not better, possibly worse".
2. **Memory helps when there is a whale.** In the whale episodes of the mixed market, with both versions together, the GRU earns 22% more than the MLP and the Transformer that sees the history (`TempT`) earns 36% more. Both versions agree. Without a whale there is no gain, and in the flow market `TempT` is even worse than the MLP.
3. **A GRU is enough.** `TempT` earns more in whale episodes, but it also loses more in the worst 5% of episodes. When training only on the strategic market, the GRU's advantage appears in both versions (+0.33 and +0.18), while that of `TempT` is not stable (+0.16 and +0.04).
4. **Inputs matter more than architecture.** Without price drift and order flow, reward in the strategic market falls by 18% for the MLP and 23% for the GRU. Telling the MLP the whale's direction raises its reward from 2.29 to 2.80, and the average of its worst 5% of episodes from -0.42 to +1.20.

### How to lower the risk

![Average profit and worst case for each penalty strength](../../figures/report_penalty.png)

*Higher means more profit. Further right means smaller losses in the worst case. The numbers are penalty strengths.*

5. **Direction prediction plus a fixed inventory penalty is the most useful improvement.** Direction prediction raises the GRU's reward by 7%. Adding a fixed penalty of 0.15 cuts the average loss in the worst 5% of episodes by 41%, with no significant change in reward. The penalty that adapts to the network's confidence is not better. There is a hint of the opposite for `TempT`, but only one strength was tested.
6. **Tricks that make training less noisy have a cost.** Lowering the GAE lambda to 0.8 raises average reward by 5% to 6%, but losses with a whale become larger. Using larger batches only late in training is not better ([DESIGN_tricks.md](DESIGN_tricks.md)).

### What longer training does

![Results of ten times the training](../../figures/report_long.png)

*Left: average profit. Middle: average of the worst 5% of episodes. Right: average when the whale reverses midway. Blue is 1x training, orange is 10x.*

7. **Ten times the training raises average profit by 19% to 36%, but risk grows too, and it fails the criteria written beforehand.** The networks learn to hold larger positions in the whale's direction. After long training the GRU is best, the MLP second and `TempT` last; at 1x the three cannot be told apart ([DESIGN_long.md](DESIGN_long.md)).

### What happens when the market changes

![Average profit when the whale behaves differently](../../figures/report_stress.png)

*Green: trained with a whale in every episode. Blue: mixed market. Orange: mixed market with whales whose behaviour varies.*

8. **The networks learn the whale of their training market.** Networks trained only on the strategic market lose more than 9 (about 190 points) when the whale reverses midway, for all three architectures. With mixed-market training, memory earns more when the whale is steady and loses more when it reverses.
9. **Training with varied whales is a trade-off.** In three markets that neither kind of training had seen, reward is 0.50 to 0.59 lower (the main measure, fixed beforehand). It does better in noise, in flow and when the whale reverses once, but it no longer follows a steady whale.

### Does a second implementation give the same results?

10. **The main findings hold.** We repeated the same 16 experiments with PyTorch on Colab. Over 27 comparisons, average reward differs by 0.03 on average and by 0.10 at most, and no difference is significant after correction. The two versions drift apart after a few rounds because of rounding, so this amounts to repeating the training. They share one simulator, so it does not test the simulator itself; that was checked separately, trade by trade (`checks/verify_replay.py`).

## Problems found in the project code

The first two items below, along with closing the position at the end, far-away old orders and dropped inputs, are fixed in the project code (`simulation/`, `rl_files/env_config.py`, `tests/test_market_making_mode.py`). The old `rewards/` are results from before the fix.

- **Hidden 20 lots:** `ExecutionAgent.reset` started the agent with 20 lots while reporting an inventory of 0, and sold them only at the close. Even a policy that never placed an order made a profit or loss (`checks/hidden_inventory.py`).
- **Order size calculation:** the target size was `action x (10 - lots already on the book)`, so once the quota was full the next step cancelled every order and lost its place in the queue. This conclusion comes from reading the code.
- **Temporal attention v1-v4:** in the PPO update, the history came from a shuffled minibatch instead of the real history, so those results are unreliable. This also comes from reading the code.

## Experiment setup

| | Corrected market (`--mode fixed`) | Original rules (`--mode orig`) |
|---|---|---|
| Starting inventory | 0 | hidden 20 lots |
| Inputs | 41 numbers, with drift, order flow and queue size at each price | the project's original 63 numbers |
| Reward per step | change in profit and loss, with the position valued at the mid price | cash from trades only |

Common settings: fees included, PPO, 6 training seeds per setup, and 2,000 new test episodes per network (about 4,000 in the mixed market). Training is 200,000 steps (410,000 for the doubled runs); the original project used 640,000.

| Network | Description |
|---|---|
| `MLP`, `MLPBig` | the project's baseline; a version with about 1.8 times the parameters |
| `PoolT` | the project's Transformer: 5 price-level tokens, current moment only |
| `LevelT`, `LevelNoAtt` | 10 price-level tokens + 1 state token; the second has no attention |
| `TempT` | a Transformer over every step of the episode so far |
| `GRU`, `EMA`, `MLPHist` | other kinds of memory: recurrent network, learned decaying average, the whole history as direct input |

## Files

- `fastsim.py`: fast simulator. `nn.py`: automatic differentiation in NumPy (Windows policy on the development computer blocks PyTorch). `models.py`: all networks.
- `train.py`: main training program. `train_nodrift.py`, `train_oracle.py`, `train_mix.py`: hidden inputs, known whale direction, mixed market.
- `baselines.py`: simple quoting rules without learning.
- `train_belief.py`, `analyze_belief.py`: direction prediction and inventory penalty (design in [DESIGN_belief.md](DESIGN_belief.md)).
- `whales.py`, `train_robust.py`, `stress.py`, `why_random.py`: varied whales, their training, stress tests and analysis of the causes (design in [DESIGN_robust.md](DESIGN_robust.md)).
- `train_tricks.py`, `run_tricks.sh`, `analyze_tricks.py`, `why_tricks.py`: small experiment on less noisy training.
- `mixsim.py`, `train_long.py`, `run_long.sh`, `analyze_long.py`, `why_long.py`: ten times the training (can be interrupted and continued) and its analysis.
- `torch_results/`, `torch_replication.py`: PyTorch results finished on Colab on 2026-12-25, and which findings hold in both versions. `compare.txt` and `replication.txt` are the full tables.
- `cloud_train.sh`: training on a cloud machine; it stops on time and continues from the last checkpoint. For Kaggle, use `kaggle_train.ipynb` in the main folder.
- `torch_models.py`, `torch_study.py`, `torch_compare.py`: the same experiments in PyTorch. They start from the NumPy version's initial weights, markets and random numbers in `reference/`, and run on Colab with `colab_torch_study.ipynb`.
- `rule_trend.py`, `rule_stress.py`: simple rules with tuned parameters.
- `report_template.md`, `report_numbers.py`, `build_report.py`: build `REPORT.md` and `REPORT.pdf` in the main folder. Edit the text in `report_template.md`; the numbers are filled in automatically.
- `make_figures.py`: figures for the report and the READMEs (`figures/report_*.png`).
- `make_flowchart.py`: pipeline diagram (`figures/pipeline_en.png`).
- `progress.py`: live training progress page.
- `checks/`: test programs; `expected/` holds the statistical comparison output from that time.
- `out/`: training results of the NumPy version, about 150 MB, not on GitHub. Training again recreates them.

## Running it

You need numpy and scipy. In a fresh download, `torch_compare.py torch_results` and `torch_replication.py` work directly; `compare.py`, `stress.py`, `make_figures.py` and `build_report.py` need the training results in `out/`. Programs in `checks/` that use the original simulator also need the project's own packages.

```bash
python compare.py                              # rebuild RESULTS.md
python make_figures.py                         # redraw the report figures (needs matplotlib)
python build_report.py                         # rebuild REPORT.md and REPORT.pdf (the PDF needs Chrome or Edge)
python stress.py; python stress.py report      # stress tests
python progress.py                             # live progress, http://localhost:8765
python baselines.py noise                      # simple rules
python checks/gradcheck.py                     # gradient check
python checks/verify_replay.py strategic 12 5 fixed  # trade-by-trade match with the corrected project (orig = rules before the fix)
python checks/check_belief.py                  # direction prediction and penalty
python checks/gradient_noise.py GRU 0 trained  # noise per batch, compares the noise-reduction tricks (results in out/gradient_noise.csv)
python checks/check_tricks.py                  # training program with less noise
python torch_compare.py torch_results          # compare PyTorch and NumPy results
python torch_replication.py                    # which findings hold in both versions
python checks/check_long.py                    # combined simulator and long training program
python checks/check_torch.py                   # PyTorch and NumPy compute the same results (needs PyTorch)
python checks/check_whales.py                  # varied whales
python checks/verify_stats.py noise 40 11      # statistical match with the original
python checks/hidden_inventory.py strategic 60 # hidden 20 lots
PY=python bash run_long.sh                     # ten times the training, about 4 hours
MINUTES=660 bash cloud_train.sh run_long.sh    # cloud (Linux), at most 11 hours
PY=python bash run_all.sh                      # train everything again, about 7 hours, overwrites out/
```

## Limitations

- The market is simulated, not real data.
- Each setup has only 6 seeds, and we made many comparisons without correcting the p values. Results with p between 0.01 and 0.05 are only preliminary evidence.
- The memory networks are a follow-up experiment added after the GRU did well. They were not planned beforehand.
- In the mixed market, each market type gets less than half the training it gets alone, so the rewards of the two cannot be compared directly.
- Profit in the strategic market comes mainly from holding inventory in the whale's direction, which is closer to trend following.
