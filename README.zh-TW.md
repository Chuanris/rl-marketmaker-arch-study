# 強化學習做市:MLP、GRU 還是 Transformer?

[English](README.md) | **繁體中文**

[![在 Colab 開啟](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chuanris/rl-marketmaker-arch-study/blob/main/colab_torch_study.ipynb)
&nbsp; **[完整報告](REPORT.md)**(英文,[PDF](REPORT.pdf)) &nbsp;·&nbsp; **[所有結果表格](experiments/arch_study/RESULTS.md)**(英文) &nbsp;·&nbsp; **[實驗說明](experiments/arch_study/README.zh-TW.md)**

做市商同時掛買單和賣單,想賺中間的價差。這個專案用強化學習(PPO)在模擬的訂單簿上訓練做市模型,只問一個問題:**Transformer 有沒有比簡單的 MLP 好?**

**簡短答案:** 光是換成 Transformer 沒有比較好。市場裡有單向大戶時,「記得前幾步」才有幫助,而且小型的 GRU 就能得到大部分好處。

![各模型的平均獲利和 MLP 的差距](figures/report_memory.png)

*平均獲利和 MLP 的差距。單位是「點」,一點等於一手漲一個最小價位。在線的右邊代表比較好。黑色是兩個版本合併,6 個訓練 seed,95% 信賴區間。*

## 主要結果

| 問題 | 答案 |
| --- | --- |
| 對當下的盤面做 attention 有用嗎? | 沒有。Snapshot Transformer(只看當下)在三個市場都沒有贏 MLP。 |
| 記憶有用嗎? | 有大戶時有用。混合市場的大戶回合中,GRU 比 MLP 多賺 22%,Temporal Transformer(看歷史)多 36%。沒有大戶時沒有好處。 |
| 整體哪個模型最好? | GRU。訓練 10 倍後,它每回合賺 27.5 點,MLP 26.0 點,Temporal Transformer 23.8 點。 |
| 訓練更久就夠了嗎? | 不夠。訓練 10 倍讓平均獲利多 19% 到 36%,但最差 5% 的回合變糟 73% 到 76%。 |
| 什麼方法能降低風險? | 方向預測加上固定庫存懲罰。它讓 GRU 在最差 5% 回合的虧損少 41%,平均獲利沒有顯著改變。 |
| 還有什麼弱點? | 用穩定的大戶訓練出來的模型,遇到大戶反向時會虧錢。 |

所有結果都來自模擬市場。不確定性、失敗的嘗試和限制寫在[報告](REPORT.md)裡。

<details>
<summary><b>每個模型的獲利和風險</b></summary>

每回合的點數,NumPy 版,6 個 seed。「最差 5%」是最差 5% 回合的平均結果。

| 模型 | Noise | Flow | Strategic(大戶) | 混合 | 混合,最差 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 25.8 | 30.0 | 45.7 | 19.2 | -12.8 |
| Snapshot Transformer | 26.2 | 29.8 | 43.9 | 沒有跑 | 沒有跑 |
| GRU | 25.5 | 29.9 | 52.3 | 20.6 | -14.3 |
| Temporal Transformer | 24.9 | 28.3 | 49.0 | 20.2 | -18.2 |

PyTorch 版的結果相同:27 個比較平均只差 0.7 點。

</details>

![10 倍訓練的結果](figures/long_training_zh.png)

*訓練 10 倍:賺得更多,但在壞的回合和大戶反向時也虧更多。黑點是各個訓練 seed。*

## 運作方式

![訓練和測試流程](figures/pipeline_en.png)

模型每回合做 10 次決策。每次把買賣兩邊各最多 10 手,分到市價單、五個價位的限價單,或不掛單。獎勵是扣掉手續費後的資產變化。

![每種模型看得到什麼](figures/report_models.png)

*藍色方塊是模型看得到的時間點。*

| 市場 | 還有誰在交易 |
| --- | --- |
| `noise` | 隨機買賣的交易者 |
| `flow` | 同樣的交易者,但會對買賣雙方的不平衡做出反應 |
| `strategic` | flow 再加一個大戶,整個回合都往同一個隱藏的方向交易 |
| 混合 | 隨機選上面三種之一,模型不會被告知是哪一種 |

## 快速開始

**用瀏覽器。** 打開 [Colab notebook](https://colab.research.google.com/github/Chuanris/rl-marketmaker-arch-study/blob/main/colab_torch_study.ipynb),從上往下執行。完整的 PyTorch 實驗約需 5 小時計算時間,不需要 GPU,因為模擬器只用 CPU。關掉網頁前要先下載結果。

**用自己的電腦。** 下面的指令會比較兩份已存好的結果,只要幾秒:

```bash
git clone https://github.com/Chuanris/rl-marketmaker-arch-study.git
cd rl-marketmaker-arch-study/experiments/arch_study
pip install numpy scipy
python torch_replication.py
```

## 重現結果

在 `experiments/arch_study` 裡執行。訓練只需要 `numpy` 和 `scipy`。時間是桌上型電腦同時跑 6 個程序的時間;Colab 的時間是總計算時間。

| 結果 | 指令 | 時間 |
| --- | --- | --- |
| 各市場的模型比較,NumPy | `PY=python bash run_all.sh` | 約 7 小時 |
| 同樣的實驗,PyTorch | [`colab_torch_study.ipynb`](colab_torch_study.ipynb) | 約 5 小時 |
| 方向預測和庫存懲罰 | `PY=python bash run_belief.sh` | 約 2.5 小時 |
| 會變化的大戶 | `PY=python bash run_robust.sh` | 約 1 小時 |
| 10 倍訓練 | `PY=python bash run_long.sh` | 約 4 小時 |
| 市場改變,不重新訓練 | 先 `python stress.py`,再 `python stress.py report` | 幾分鐘 |
| 所有表格 | `python compare.py` | 約 1 分鐘 |
| 圖、報告和 PDF(另需 `matplotlib`) | 先 `python make_figures.py`,再 `python build_report.py` | 約 1 分鐘 |

最後三列需要 `out/` 裡的訓練結果,檔案太大,沒有放在這裡。要在免費的雲端機器上長時間訓練,請用 [`kaggle_train.ipynb`](kaggle_train.ipynb):時間到會停,下次從存檔接著跑。

## 原本的 PyTorch 環境

這個研究用的是專案模擬器的快速版本。原本的 Gym 環境、PPO 訓練和 notebook 都還在:

```bash
pip install -r requirements.txt
python -m pytest -q tests/                  # 62 個測試
bash rl_files/ablation_runner.sh --debug    # 很短的訓練
```

> **舊的結果不能直接比較。** 第一版每回合開局就有隱藏的 20 手部位,而且漏掉兩組輸入。兩個問題都已修正。第一次的 ablation、attention 圖和修改紀錄保留在 [docs/FIRST_VERSION.md](docs/FIRST_VERSION.md)(英文)。

## 檔案結構

```text
REPORT.md, REPORT.pdf        完整報告(英文)
experiments/arch_study/      這個研究:模擬器、模型、訓練、分析、結果
  torch_study.py             PyTorch 版             torch_results/   它的結果
  train*.py                  NumPy 版               RESULTS.md       所有表格
  DESIGN_*.md                每個實驗開始前寫好的成功標準
  checks/                    檢查模擬器和訓練程式的程式
simulation/, limit_order_book/   原本的環境和訂單簿
rl_files/                    原本的 PPO 訓練和模型
tests/                       原本環境的測試
figures/                     這一頁和報告的圖
```

## 致謝

- 南加州大學(USC)CSCI 566(Deep Learning and its Applications)課程專案。
- Salman Sattar 寫了原本的雙邊做市環境、訓練程式和第一個 Transformer 的大部分內容。
- 訂單簿模擬器擴充自 [moritzweiss/rlte](https://github.com/moritzweiss/rlte),也就是 Cheridito 和 Weiss 的論文 [*Reinforcement Learning for Trade Execution with Market and Limit Orders*](https://arxiv.org/abs/2507.06345) 的程式。
