# RL Market Maker: MLP, GRU or Transformer?

**English** | [繁體中文](README.zh-TW.md)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chuanris/rl-marketmaker-arch-study/blob/main/colab_torch_study.ipynb)
&nbsp; **[Report](REPORT.md)** ([PDF](REPORT.pdf)) &nbsp;·&nbsp; **[All result tables](experiments/arch_study/RESULTS.md)** &nbsp;·&nbsp; **[Study details](experiments/arch_study/README.md)**

A market maker offers to buy and sell at the same time and tries to earn the difference. This project trains market makers with reinforcement learning (PPO) on a simulated order book and asks one question: **does a Transformer do better than a simple MLP?**

**Short answer:** not by itself. Memory of earlier decisions helps when a large one-directional trader (a "whale") is in the market, and a small GRU is enough to get most of that benefit.

![Average profit compared with the MLP](figures/report_memory.png)

*Average profit compared with the MLP, in points (one lot gaining one price tick). Right of the line is better. Black: both implementations together, six training seeds, 95% interval.*

## Main results

| Question | Answer |
| --- | --- |
| Does attention over the current order book help? | No. The Snapshot Transformer beats the MLP in none of the three markets. |
| Does memory help? | Yes, with a whale. In the mixed market's whale episodes the GRU earns 22% more than the MLP and the Temporal Transformer 36% more. Without a whale there is no gain. |
| Which network is best overall? | The GRU. After ten times the training it earns 27.5 points per episode, the MLP 26.0 and the Temporal Transformer 23.8. |
| Is more training enough? | No. Ten times the training raises average profit by 19% to 36% but makes the worst 5% of episodes 73% to 76% worse. |
| What lowers the risk? | Direction prediction plus a fixed inventory penalty. For the GRU it cuts losses in the worst 5% of episodes by 41% with no significant change in average profit. |
| What is still weak? | Policies trained with a steady whale lose money when the whale reverses. |

All results are from a simulated market. The [report](REPORT.md) gives the uncertainty, the failed ideas and the limitations.

<details>
<summary><b>Profit and risk for each network</b></summary>

Points per episode, NumPy version, six seeds. "Worst 5%" is the average result in the worst 5% of episodes.

| Network | Noise | Flow | Strategic (whale) | Mixed | Mixed, worst 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 25.8 | 30.0 | 45.7 | 19.2 | -12.8 |
| Snapshot Transformer | 26.2 | 29.8 | 43.9 | not run | not run |
| GRU | 25.5 | 29.9 | 52.3 | 20.6 | -14.3 |
| Temporal Transformer | 24.9 | 28.3 | 49.0 | 20.2 | -18.2 |

The PyTorch version gives the same picture: over 27 comparisons the average difference is 0.7 points.

</details>

![Ten times the training](figures/report_long.png)

*Ten times the training: more profit, but larger losses in bad episodes and when the whale reverses. Dots are training seeds.*

## How it works

![Training and testing pipeline](figures/pipeline_en.png)

The agent makes 10 decisions per episode. Each time it splits up to 10 lots per side between a market order, limit orders at five prices, and no order. The reward is the change in wealth after fees.

![What each network can see](figures/report_models.png)

*Blue boxes are the moments each network can use.*

| Market | Who else trades |
| --- | --- |
| `noise` | Traders who buy and sell at random |
| `flow` | The same traders, reacting to an imbalance between buyers and sellers |
| `strategic` | Flow, plus one whale that trades in one hidden direction for the whole episode |
| mixed | One of the three at random; the agent is not told which |

## Quick start

**In the browser.** Open the [Colab notebook](https://colab.research.google.com/github/Chuanris/rl-marketmaker-arch-study/blob/main/colab_torch_study.ipynb) and run the cells from the top. The full PyTorch study takes about 5 hours of computing and needs no GPU, because the simulator runs on the CPU. Download the results before you close the page.

**On your computer.** This compares the two stored sets of results and takes a few seconds:

```bash
git clone https://github.com/Chuanris/rl-marketmaker-arch-study.git
cd rl-marketmaker-arch-study/experiments/arch_study
pip install numpy scipy
python torch_replication.py
```

## Reproduce the results

Run these in `experiments/arch_study`. Training uses only `numpy` and `scipy`. Times are for six processes on a desktop computer; Colab time is total computing time.

| Result | Command | Time |
| --- | --- | --- |
| Networks compared in each market, NumPy | `PY=python bash run_all.sh` | about 7 hours |
| The same in PyTorch | [`colab_torch_study.ipynb`](colab_torch_study.ipynb) | about 5 hours |
| Direction prediction and inventory penalty | `PY=python bash run_belief.sh` | about 2.5 hours |
| Unpredictable whales | `PY=python bash run_robust.sh` | about 1 hour |
| Ten times the training | `PY=python bash run_long.sh` | about 4 hours |
| Changed markets, no retraining | `python stress.py`, then `python stress.py report` | minutes |
| All tables | `python compare.py` | about 1 minute |
| Figures, report and PDF (also needs `matplotlib`) | `python make_figures.py`, then `python build_report.py` | about 1 minute |

The last three rows need the training output in `out/`, which is too large for this repository. For long runs on a free cloud machine, use [`kaggle_train.ipynb`](kaggle_train.ipynb): it stops on time and continues from the last checkpoint.

## The original PyTorch environment

The study uses a fast copy of the project's simulator. The original Gym environment, PPO training and notebook are still here:

```bash
pip install -r requirements.txt
python -m pytest -q tests/                  # 62 tests
bash rl_files/ablation_runner.sh --debug    # short training run
```

> **Older results are not comparable.** The first version started each episode with a hidden position of 20 lots and dropped two groups of inputs. Both are fixed. The first ablation study, its attention maps and the change log are kept in [docs/FIRST_VERSION.md](docs/FIRST_VERSION.md).

## Repository layout

```text
REPORT.md, REPORT.pdf        full report
experiments/arch_study/      this study: simulator, networks, training, analysis, results
  torch_study.py             PyTorch version        torch_results/   its results
  train*.py                  NumPy version          RESULTS.md       all tables
  DESIGN_*.md                success criteria written before each experiment
  checks/                    programs that test the simulator and the training code
simulation/, limit_order_book/   original environment and order book
rl_files/                    original PPO training and networks
tests/                       tests of the original environment
figures/                     figures in this page and the report
```

## Credits

- Course project for CSCI 566 (Deep Learning and its Applications), University of Southern California.
- Salman Sattar wrote most of the original two-sided environment, the training code and the first Transformer.
- The order book simulator extends [moritzweiss/rlte](https://github.com/moritzweiss/rlte), the code of Cheridito and Weiss, [*Reinforcement Learning for Trade Execution with Market and Limit Orders*](https://arxiv.org/abs/2507.06345).
