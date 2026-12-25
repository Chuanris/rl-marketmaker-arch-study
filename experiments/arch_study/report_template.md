# Does a Transformer Make a Better Market Maker?

*CSCI 566 course project, University of Southern California. Code: [github.com/Chuanris/rl-marketmaker-arch-study](https://github.com/Chuanris/rl-marketmaker-arch-study)*

## Abstract

A market maker earns money by offering to buy and sell at the same time, and loses money when the price moves against the position it builds up. We train market-making agents with reinforcement learning (PPO) on a simulated limit order book and ask whether a Transformer policy does better than a plain multilayer perceptron (MLP). We compare four networks in markets with and without a large one-directional trader, a "whale", with six training seeds per result, and we repeat the main comparisons in a second implementation. A Transformer that reads only the current order book does not beat the MLP in any of the three markets where we tried it. Networks that remember earlier decisions earn {{W_GRU_PCT}} to {{W_TT_PCT}} more than the MLP when a whale is present but hidden among other market types. A small recurrent network (GRU) gets most of this gain, so the benefit comes from memory rather than from attention. Ten times more training raises average profit by {{L_GAIN}}, but it also makes the worst losses {{L_TAIL}} larger. The most useful change was a simple one: predicting the price direction and penalising inventory during training cut the GRU's worst losses by {{PEN_CUT}} with no significant change in average profit.

## 1. Introduction

A market maker posts a price at which it will buy and a slightly higher price at which it will sell. When both orders fill, it earns the difference. The danger is inventory: if it has just bought and the price then falls, the loss can be larger than many small gains. A good policy must therefore decide where to quote, how much to quote, and when to step back.

Reinforcement learning suits this problem because each quote changes the inventory and therefore the decisions that follow. Our project started from an MLP policy and a Transformer policy that applies attention to the levels of the order book. We ask three questions:

1. Does the Transformer earn more than the MLP, and if so, in which markets?
2. If some network does better, is the reason attention, memory or something else?
3. Do the trained policies still work when the market changes?

**What we found**

- Attention over the current order book does not help. Memory helps, but only when a whale is present.
- The GRU is enough. After long training it beats both the MLP and the Transformer with memory.
- More training and more memory both lead to larger positions, which means more profit in normal episodes and larger losses in bad ones.
- Predicting the price direction and adding a fixed inventory penalty lowers risk at almost no cost.
- Policies trained with a steady whale lose money when the whale changes direction. Training on unpredictable whales moves this weakness but does not remove it.

## 2. Related work

**Market making with reinforcement learning.** Our simulator and policy build on Cheridito and Weiss [1], who train agents that split an order between market and limit orders with a logistic-normal policy. Their later paper [2] uses the same kind of policy for market making, with a deep-set encoder for sets of orders that vary in length. Guo et al. [3] combine convolution and attention to extract features from real order book data.

**Robustness.** Spooner and Savani [4] train a market maker against an adversary to make it robust to changed conditions. Moret and Lillo [5] show that persistent one-directional order flow causes large losses for a policy trained in a stationary market, and that training under changing regimes with a belief signal helps. Our whale experiments study a similar weakness.

**Memory and Transformers in reinforcement learning.** Ni et al. [6] separate two abilities: remembering the past, and linking an action to a reward much later. They find that Transformers improve the first but not the second. This fits our result that a network with memory helps only when the past contains hidden information.

## 3. Method

### 3.1 Markets

An episode lasts 150 time units. The agent acts every 15 units, so it makes 10 decisions. All markets use the same order book simulator and differ in who else is trading.

| Market | Other traders | What happens to the price |
| --- | --- | --- |
| Noise | Orders arrive at random | No trend |
| Flow | The same traders react to an imbalance between buyers and sellers | Short-term momentum |
| Strategic | Flow, plus one whale that picks a direction at random and trades every 3 time units until the end | A lasting trend |
| Mixed | Each episode is one of the three above, and the agent is not told which | Unknown to the agent |

![Price paths in the three markets](figures/report_markets.png)

*Figure 1. Mid-price in each market when the agent does nothing. Thin lines are single episodes and thick lines are averages over 300 episodes. The direction of the whale is hidden from the agent.*

### 3.2 What the agent sees, does and earns

![Training and testing pipeline](figures/pipeline_en.png)

*Figure 2. The training and testing pipeline. The number of episodes refers to the main experiments; Section 4.4 uses ten times as many.*

**Observation.** 41 numbers: time, inventory, spread, the volumes at the five best prices on each side, the agent's own orders and the volume queued ahead of them, the price change so far, and the recent order flow. The whale's presence and direction are not included.

**Action.** On each side the agent divides up to 10 lots between a market order, limit orders at the five best prices, and no order. The policy samples six numbers per side from a normal distribution and turns them into shares with a softmax (a logistic-normal policy).

**Reward.** The change in total wealth since the last decision, divided by 20:

```text
wealth = cash after fees and rebates + inventory x mid-price
reward = (wealth now - wealth at the last decision) / 20
```

At the end of the episode any remaining position is closed with market orders. Limit orders that fill earn a rebate of 0.02% of the traded value and market orders pay a fee of 0.03%.

**Units.** This report gives profit in **points**. One point is one lot gaining one price tick. An average profit of 26 points means that the agent ends an average episode 26 points ahead after fees. Files in the repository use the raw return, which is points divided by 20.

### 3.3 Networks

![What each network can see](figures/report_models.png)

*Figure 3. What each network uses when it decides. Blue boxes are the moments that it can see.*

The first two networks see only the present. The Snapshot Transformer is the design our project started with: it applies attention to the five price levels of the current book. The GRU carries a memory of 64 numbers from one decision to the next. The Temporal Transformer applies attention to all decisions made so far in the episode. Everything else is identical: inputs, action distribution, optimiser and training data budget.

### 3.4 Training

We use proximal policy optimisation (PPO) [7] with clip range 0.2, learning rate 0.0005, 4 epochs of 4 minibatches, value-loss weight 0.5, gradient clipping at 0.5 and no discounting. The standard deviation of the policy falls linearly from 1 to 0.32. Each network trains on about 20,500 episodes in a single market or 25,800 in the mixed market.

### 3.5 Evaluation

- **Seeds.** Every result uses six independent training runs. A test compares runs, not episodes, because episodes played by one trained policy do not show how much training varies.
- **New episodes.** Each trained policy plays its average action in about 2,000 new episodes (about 4,000 in the mixed market).
- **Risk.** Besides average profit we report the average result in the worst 5% of episodes. A policy that earns more by taking larger bets shows up here.
- **Tests.** We use Welch *t*-tests, or paired tests when the same seeds are trained in two ways. P-values are uncorrected unless we say "Holm". For the penalty, unpredictable-whale and long-training experiments we wrote down the criterion for success before training.
- **Baseline without learning.** A hand-written rule quotes less on the side that would increase its position. We tuned it separately for each market.

### 3.6 Errors we fixed in the first version

Our first environment started every episode with a hidden position of 20 lots that was missing from the reported inventory. A policy that never traded should earn zero, but it won or lost money depending on the direction of the whale. The first configuration also dropped the price-change and order-flow inputs. We fixed both, along with two smaller errors: short positions were not closed at the end, and old orders far from the best price were never cancelled. Results from before these fixes, including the [first ablation study](docs/FIRST_VERSION.md), cannot be compared with the results below. Under the original rules, retraining with six seeds showed no difference between the MLP and the Snapshot Transformer in any market (p = 0.87, 0.33 and 0.89).

## 4. Results

### 4.1 Memory helps when there is a whale

![Profit compared with the MLP](figures/report_memory.png)

*Figure 4. Average profit compared with the MLP. Black shows both implementations together (six seeds, 95% interval); blue and orange show each one separately. Right of the line is better than the MLP. The Snapshot Transformer was not trained on the mixed market.*

**Table 1. One network per market.** Average profit in points, ± the standard deviation over six seeds, and the average result in the worst 5% of episodes.

{{TABLE_SINGLE}}

**The Snapshot Transformer does not beat the MLP.** The difference is {{N_SNAP}} points in the noise market, {{F_SNAP}} in flow and {{S_SNAP}} in strategic. Only the last is significant ({{S_SNAP_P}}, uncorrected, and we ran this pooled test after seeing the data). We conclude that the Snapshot Transformer is no better and may be worse.

**The GRU wins when a whale is always present.** It earns {{S_GRU|abs}} points more than the MLP (95% interval {{S_GRU_CI}}, {{S_GRU_P}}), and the gain appears in both implementations. An MLP that receives all earlier observations as one long input also gains {{S_HIST|abs}} points, which again points to memory. The Temporal Transformer gains only {{S_TT|abs}} points here and the interval includes zero ({{S_TT_CI}}).

**Memory does not help elsewhere.** In the flow market the Temporal Transformer earns {{F_TT|abs}} points less than the MLP ({{F_TT_P}}), and in the noise market a tuned rule without learning has the highest average profit, although the trained policies have smaller losses in the worst episodes.

**Table 2. Mixed market with a hidden type.** Average profit in points.

{{TABLE_MIXED}}

When the market type is hidden, both memory networks earn clearly more in episodes with a whale: the GRU {{W_GRU|abs}} points ({{W_GRU_P}}) and the Temporal Transformer {{W_TT|abs}} points ({{W_TT_P}}), which is {{W_GRU_PCT}} and {{W_TT_PCT}} more than the MLP. Averaged over all three market types the gain is below one point. The Temporal Transformer pays for its gain with risk: in the worst 5% of episodes it does {{M_TT_TAIL}} points worse than the MLP ({{M_TT_TAIL_P}}).

### 4.2 Information matters more than the network

Two tests show how much the inputs are worth in the strategic market. Removing the price-change and order-flow inputs cost the MLP {{NODRIFT_MLP}} of its profit and the GRU {{NODRIFT_GRU}}. Telling the MLP the whale's direction raised its profit from {{ORACLE_0}} to {{ORACLE_1}} points and turned its worst 5% from {{ORACLE_T0}} to +{{ORACLE_T1}} points. Knowing the direction is worth about twice as much as switching from an MLP to a GRU. This suggests why memory helps: it lets the network work out the direction from what has already happened.

### 4.3 Direction prediction and an inventory penalty reduce risk

We gave the GRU one extra output that predicts how the price will move until the last decision, and we added a training penalty that grows with the square of the position. We tested a fixed penalty and one that is smaller when the network is confident that the price will move in favour of its position. The penalty is used only in training; all results below are actual profit.

![Average profit against the worst five percent](figures/report_penalty.png)

*Figure 5. Average profit and worst-case result for each penalty strength (GRU, mixed market, six new seeds). Up means more profit and right means smaller losses in bad episodes.*

**Table 3. GRU in the mixed market.** Points per episode.

{{TABLE_PENALTY}}

Prediction alone raised average profit by {{PRED}} ({{PRED_P}}). Adding a fixed penalty of 0.15 improved the worst 5% from {{PEN_T0}} to {{PEN_T1}} points, a reduction of {{PEN_CUT}} ({{PEN_CUT_P}}), and reduced losing episodes from {{PEN_L0}} to {{PEN_L1}} per 100. Average profit did not change significantly ({{PEN_MEAN}}, {{PEN_MEAN_P}}).

The more elaborate penalty was our own idea, and it did not work better. We had decided beforehand to call it better only if it gave smaller tail losses at equal average profit. It did not: at equal average profit its worst-case result was {{SCALED|abs}} points worse on average, and the 95% interval runs from {{SCALED_LO|abs}} worse to {{SCALED_HI|abs}} better. In the Temporal Transformer the scaled penalty did better in a single test of one strength, which is a lead rather than a finding.

### 4.4 Ten times more training gives more profit and more risk

![Ten times the training](figures/report_long.png)

*Figure 6. Effect of ten times more training in the mixed market. Bars are averages and dots are the six seeds.*

**Table 4. Mixed market, 25,800 (1x) and 258,000 (10x) training episodes.** Points per episode.

{{TABLE_LONG}}

Average profit rose for all three networks, but none passed the criterion we had set, which required higher profit without a worse tail. The networks learned to hold larger positions. In whale episodes, profit from price moves while holding a position rose from {{MOVE_MLP_1}} to {{MOVE_MLP_10}} points for the MLP and from {{MOVE_GRU_1}} to {{MOVE_GRU_10}} for the GRU. When we made the whale reverse halfway, the longer-trained GRU lost {{REV_GRU_10|abs}} points on average instead of {{REV_GRU_1|abs}}. Profit per unit of risk (average divided by standard deviation) did not improve: it went from {{RATIO_MLP}} for the MLP, {{RATIO_GRU}} for the GRU and {{RATIO_TempT}} for the Temporal Transformer.

With short training the three networks could not be told apart. With long training the GRU led the MLP by {{L_GM|abs}} points (Holm {{L_GM_P}}), and the Temporal Transformer trailed the MLP by {{L_TM|abs}} ({{L_TM_P}}) and the GRU by {{L_TG|abs}} ({{L_TG_P}}). Two of the six Temporal Transformer runs got worse late in training. A constant learning rate may be the cause, but we did not test that.

### 4.5 The policies break when the whale changes

![Performance under changed whales](figures/report_stress.png)

*Figure 7. Average profit in changed markets, without retraining. Each symbol is the average over six seeds. Colour shows the training market and shape shows the network.*

**Table 5. Average profit in changed markets.** Points per episode. The policies trained only on the strategic market had twice the training. The inventory rule does not follow the trend, unlike the rule in Table 1.

{{TABLE_STRESS}}

**Training on one market creates a specialist.** Policies trained only with a whale earn about 55 points when the whale is steady. They lose at least {{SPEC_REV}} points when it reverses and at least {{SPEC_CALM}} when there is no whale. This holds for every network, so the training market matters more than the architecture.

**Memory makes the bet larger.** Among policies trained on the mixed market, the Temporal Transformer earns {{X_TT_STEADY|abs}} points more than the MLP against a steady whale ({{X_TT_STEADY_P}}) and {{X_TT_REV|abs}} points less when the whale reverses ({{X_TT_REV_P}}). The GRU earns {{X_GRU_STEADY|abs}} more ({{X_GRU_STEADY_P}}) and {{X_GRU_REV|abs}} less ({{X_GRU_REV_P}}).

**Training on unpredictable whales is a trade-off.** We also trained on whales that trade at different speeds and sometimes reverse. Our criterion, set beforehand, was the average profit in the three whale markets that neither training had seen (stops halfway, reverses twice, 2.4x faster). It fell by {{RANDOM}} points ({{RANDOM_P}}). These policies did better in the calm markets (by {{RANDOM_CALM}} points) and no longer lost money when a whale reversed once, but they stopped following a steady whale.

### 4.6 The main results hold in a second implementation

We first wrote the networks and training in NumPy and then rewrote them in PyTorch. Both versions start from the same weights and random numbers, and after the first training round they differ by less than 0.0000001. Rounding then makes them drift apart, so the PyTorch run works almost like a repeat of the training. Both versions use the same simulator, so this does not test the simulator itself; for that we replayed identical orders in the fast simulator and in the corrected project environment and got the same order books and the same rewards. Over {{REP_N}} comparisons the average difference in profit was {{REP_AVG}} points and the largest was {{REP_MAX}}. None was significant (smallest Holm p = {{REP_HOLM}}).

The repeat was useful. It confirmed the GRU's advantage with a whale and both memory networks' advantage in the mixed market's whale episodes. It did not confirm the Temporal Transformer's advantage when trained only on the strategic market, which fell from {{S_TT_N}} to {{S_TT_T}} points.

### 4.7 What did not work

- **Larger batches late in training** lowered average profit by {{TR_grow|abs}} points (Holm {{TR_grow_P}}) with the same amount of data.
- **Shorter credit assignment** (GAE lambda 0.8) raised average profit by {{TR_lam|abs}} points (Holm {{TR_lam_P}}) but made the worst 5% worse, from {{TR_TAIL_MLP_now}} to {{TR_TAIL_MLP_lam}} points for the MLP and from {{TR_TAIL_GRU_now}} to {{TR_TAIL_GRU_lam}} for the GRU. We did not adopt it.

## 5. Discussion

**Why does attention over the book not help?** The book has only five levels per side, and the inputs already include the imbalance between them. An MLP can use these numbers directly. Attention may be worth more with a deeper book or a longer history.

**Why does memory help, and why is a GRU enough?** The whale's direction is hidden, and one glance at the book says little about it. Several decisions together reveal it. An episode has only 10 decisions, so a memory of 64 numbers is enough to hold this information. The Transformer's ability to look far back has little to work with here.

**What should a practitioner take from this?** Compare networks on losses as well as profit, and test them in a market that differs from the training market. In our experiments the inputs and the training market changed the result more than the choice of network did, and a simple penalty was the cheapest way to lower risk.

## 6. Limitations

- The market is simulated. We did not test on real order book data. Random traders in our simulator choose to buy or sell independently, while real order signs are correlated over long periods [8].
- Each result has six seeds and we made many comparisons. P-values between 0.01 and 0.05 without correction are weak evidence.
- We added the memory networks after seeing early results, so that comparison was not planned in advance.
- The networks differ in size (24,000 to 81,000 parameters). An MLP with 43,000 parameters was not significantly better than the 24,000-parameter one in the strategic market (p = 0.10).
- We did not tune settings separately for each network. The Temporal Transformer might do better with its own learning rate.
- Even ten times our normal training is about a quarter of the 1,024,000 episodes used by Cheridito and Weiss [2].
- The direction prediction and penalty have not been tested with ten times the training or against a second implementation.
- Much of the profit in the strategic market comes from following the whale, which is closer to trend following than to market making.

## 7. Conclusion

A Transformer is not automatically a better market maker than an MLP. Attention over the current order book added nothing we could measure. Memory helped when a hidden whale pushed the price in one direction, and a small GRU was the best choice overall. More memory and more training both made the agent bet more on a continuing trend, which raised average profit and made bad episodes worse. The next experiment we recommend is long training together with direction prediction and the inventory penalty: long training raised profit, and the penalty lowered risk in shorter training.

## Reproducing the results

| What | Command (in `experiments/arch_study`) |
| --- | --- |
| Compare the two implementations (Tables 1 and 2) | `python torch_replication.py` |
| Train the PyTorch version, about {{REP_HOURS}} hours of computing in Colab | [`colab_torch_study.ipynb`](colab_torch_study.ipynb) |
| Train the NumPy version, about 7 hours | `PY=python bash run_all.sh` |
| Ten times the training, about 4 hours | `PY=python bash run_long.sh` |
| Rebuild this report and its figures from the training output | `python make_figures.py`, then `python build_report.py` |

All result tables are in [`experiments/arch_study/RESULTS.md`](experiments/arch_study/RESULTS.md).

## References

1. P. Cheridito and M. Weiss. *Reinforcement Learning for Trade Execution with Market and Limit Orders.* [arXiv:2507.06345](https://arxiv.org/abs/2507.06345), 2025.
2. P. Cheridito and M. Weiss. *Multi-Level Market Making with Reinforcement Learning.* [arXiv:2608.18195](https://arxiv.org/abs/2608.18195), 2026.
3. H. Guo, J. Lin and F. Huang. *Market Making with Deep Reinforcement Learning from Limit Order Books.* [arXiv:2305.15821](https://arxiv.org/abs/2305.15821), 2023.
4. T. Spooner and R. Savani. *Robust Market Making via Adversarial Reinforcement Learning.* [arXiv:2003.01820](https://arxiv.org/abs/2003.01820), 2020.
5. F. Moret and F. Lillo. *Deep Learning of Robust Market Making under Regime-Switching Order Flow.* [arXiv:2609.11614](https://arxiv.org/abs/2609.11614), 2026.
6. T. Ni, M. Ma, B. Eysenbach and P.-L. Bacon. *When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment.* [arXiv:2307.03864](https://arxiv.org/abs/2307.03864), 2023.
7. J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov. *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347), 2017.
8. F. Lillo and J. D. Farmer. *The Long Memory of the Efficient Market.* [arXiv:cond-mat/0311053](https://arxiv.org/abs/cond-mat/0311053), 2003.

## Credits

The order book simulator extends [moritzweiss/rlte](https://github.com/moritzweiss/rlte). Salman Sattar wrote most of the original two-sided environment, the training code and the first Transformer.
