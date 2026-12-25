# MLP、GRU、Transformer 用在做市:架構比較實驗

[English](README.md) | **繁體中文**

**問題:** Transformer 有沒有比 MLP 好?在什麼情況下?

**答案:** 光是換成 Transformer 沒有比較好。市場裡有單向大戶時,「記得前幾步」才有幫助,而且 GRU 就夠用。

完整報告在 [REPORT.md](../../REPORT.md)(英文,[PDF](../../REPORT.pdf)),所有數字的表格在 [RESULTS.md](RESULTS.md)。

![各模型的平均獲利和 MLP 的差距](../../figures/report_memory.png)

*每回合平均獲利和 MLP 的差距。單位是「點」,一點等於一手漲一個最小價位。在線的右邊代表比 MLP 好。黑色是兩個版本合併(6 個 seed,95% 信賴區間),藍色是 NumPy 版,橘色是 PyTorch 版。*

> 下面的「報酬」是程式輸出的數字。乘以 20 就是圖和報告用的點數,例如 1.29 等於約 26 點。

## 四種主要模型

![每種模型決定掛單時看得到什麼](../../figures/report_models.png)

*藍色方塊是模型看得到的時間點。由左到右對應下面的 `MLP`、`PoolT`、`GRU`、`TempT`。*

## 結論

### 哪個模型好

1. **只看當下盤面的 Transformer(`PoolT`,專案原本的設計)沒有贏 MLP。** NumPy 版在修正後的市場和原版規則下,三個市場都沒有顯著差異。兩版合併後,它在 strategic 市場少 0.16(p = 0.01,事後分析,未校正)。所以是「沒有比較好,可能更差」。
2. **有大戶時,記憶有幫助。** 混合市場的大戶回合中,兩版合併 GRU 比 MLP 多賺 22%,看歷史的 Transformer(`TempT`)多 36%,兩版都成立。沒有大戶時沒有好處,`TempT` 在 flow 市場甚至輸給 MLP。
3. **GRU 就夠了。** `TempT` 在大戶回合賺較多,但最差 5% 回合也虧較多。只在 strategic 訓練時,GRU 的優勢兩版都成立(+0.33 和 +0.18),`TempT` 的優勢不穩定(+0.16 和 +0.04)。
4. **輸入比架構重要。** 拿掉價格漂移和訂單流後,strategic 市場的 MLP 報酬少 18%,GRU 少 23%。直接告訴 MLP 大戶方向,報酬從 2.29 升到 2.80,最差 5% 回合的平均從 -0.42 變成 +1.20。

### 怎麼降低風險

![每種懲罰強度的平均獲利和最差情況](../../figures/report_penalty.png)

*越上面賺越多,越右邊最差情況虧越少。數字是懲罰強度。*

5. **方向預測加固定庫存懲罰,是最實用的改進。** GRU 加上方向預測後報酬多 7%;再加固定懲罰 0.15,最差 5% 回合的平均虧損少 41%,報酬沒有顯著改變。「隨把握調整的懲罰」沒有比較好。`TempT` 上有相反的線索,但只測了一種強度。
6. **降低訓練雜訊的技巧有代價。** GAE lambda 改成 0.8 讓平均報酬多 5% 到 6%,但遇到大戶時虧更多。只把後期批次變大,沒有比較好([DESIGN_tricks](DESIGN_tricks.zh-TW.md))。

### 訓練更久會怎樣

![10 倍訓練的結果](../../figures/long_training_zh.png)

*左:平均獲利。中:最差 5% 回合的平均。右:大戶中途反向時的平均。藍色是 1 倍訓練,橘色是 10 倍。*

7. **訓練 10 倍,平均多賺 19% 到 36%,但風險也變大,沒有通過事先寫定的標準。** 模型學會拿更大的倉位跟著大戶走。練夠久之後 GRU 最好、MLP 次之、`TempT` 最差;1 倍時三者分不出高下([DESIGN_long](DESIGN_long.zh-TW.md))。

### 市場改變時會怎樣

![大戶行為改變時的平均獲利](../../figures/report_stress.png)

*綠色:每回合都有大戶的訓練。藍色:混合市場。橘色:混合市場加上行為多變的大戶。*

8. **模型學到的是訓練市場的大戶。** 只在 strategic 訓練的模型,大戶中途反向時虧超過 9(約 190 點),三種架構都一樣。混合市場訓練時,記憶讓模型在大戶穩定時多賺,反向時也多虧。
9. **用多變的大戶訓練是取捨。** 在三種都沒看過的市場,報酬少 0.50 到 0.59(事先寫定的主要指標)。它在 noise、flow 和大戶反向一次時較好,但不再跟著穩定的大戶走。

### 換一套程式重做,結果一樣嗎

10. **主要結論都成立。** 同樣的 16 組實驗在 Colab 用 PyTorch 重跑,27 個比較的平均報酬平均差 0.03,最多差 0.10,校正後沒有任何一項顯著不同。兩版在幾輪後就因小數捨入而分開,等於把訓練重做一次。兩版共用同一個模擬器,所以這不能檢驗模擬器本身;模擬器是另外用逐筆比對檢查的(`checks/verify_replay.py`)。

## 專案程式中發現的問題

以下前兩項和收盤平倉、遠處舊單、輸入被拿掉的問題,已在專案程式修正(`simulation/`、`rl_files/env_config.py`、`tests/test_market_making_mode.py`)。舊的 `rewards/` 是修正前的結果。

- **隱藏的 20 lots:** `ExecutionAgent.reset` 讓 agent 開局就持有 20 lots,回報的庫存卻是 0,收盤時才賣掉。完全不掛單的策略也會有損益(`checks/hidden_inventory.py`)。
- **掛單量計算:** 目標量是 `動作 x (10 - 已掛單量)`,所以掛滿後,下一步會全部撤單,失去排隊位置。這是讀程式碼得到的結論。
- **temporal attention v1-v4:** PPO 更新時,歷史資料來自打亂的 minibatch,不是真正的歷史,結果不可靠。這也是讀程式碼得到的結論。

## 實驗設定

| | 修正後的市場(`--mode fixed`) | 原版規則(`--mode orig`) |
|---|---|---|
| 起始庫存 | 0 | 隱藏的 20 lots |
| 輸入 | 41 維,含漂移、訂單流和各價位排隊量 | 專案原本的 63 維 |
| 每步獎勵 | 持倉以中價計算的損益變化 | 只算成交現金流 |

共同設定:含手續費、PPO、每組 6 個訓練 seed、每個模型用 2,000 個新回合評估(混合市場約 4,000)。訓練量是 20 萬步(兩倍組 41 萬步),專案原本是 64 萬步。

| 模型 | 說明 |
|---|---|
| `MLP`、`MLPBig` | 專案基準;參數加到約 1.8 倍的版本 |
| `PoolT` | 專案的 Transformer:5 個價位 token,只看當下 |
| `LevelT`、`LevelNoAtt` | 10 個價位 token + 1 個狀態 token;後者拿掉 attention |
| `TempT` | 回看這一回合每一步的 Transformer |
| `GRU`、`EMA`、`MLPHist` | 其他記憶方式:循環網路、可學習的衰減平均、直接輸入全部歷史 |

## 檔案

- `fastsim.py`:快速模擬器。`nn.py`:numpy 自動微分(這台電腦的 Windows 政策擋住了 PyTorch)。`models.py`:所有網路。
- `train.py`:主要訓練程式。`train_nodrift.py`、`train_oracle.py`、`train_mix.py`:遮住輸入、告知大戶方向、混合市場。
- `baselines.py`:不用 AI 的簡單掛單規則。
- `train_belief.py`、`analyze_belief.py`:方向預測和庫存懲罰(設計見 [DESIGN_belief](DESIGN_belief.zh-TW.md))。
- `whales.py`、`train_robust.py`、`stress.py`、`why_random.py`:會變化的大戶、訓練、壓力測試、原因分析(設計見 [DESIGN_robust](DESIGN_robust.zh-TW.md))。
- `train_tricks.py`、`run_tricks.sh`、`analyze_tricks.py`、`why_tricks.py`:降低訓練雜訊的小實驗。
- `mixsim.py`、`train_long.py`、`run_long.sh`、`analyze_long.py`、`why_long.py`:10 倍訓練(可中斷後接著跑)和分析。
- `torch_results/`、`torch_replication.py`:2026-12-25 在 Colab 跑完的 PyTorch 結果,以及哪些結論在兩版都成立。`compare.txt` 和 `replication.txt` 是完整表格。
- `cloud_train.sh`:在雲端機器上訓練,時間到會停,下次從存檔接著跑。Kaggle 用根目錄的 `kaggle_train.ipynb`。
- `torch_models.py`、`torch_study.py`、`torch_compare.py`:同一套實驗的 PyTorch 版。從 `reference/` 裡 NumPy 版的初始權重、市場和亂數開始,在 Colab 用 `colab_torch_study.ipynb` 執行。
- `rule_trend.py`、`rule_stress.py`:調過參數的簡單規則。
- `report_template.md`、`report_numbers.py`、`build_report.py`:產生專案根目錄的 `REPORT.md` 和 `REPORT.pdf`。要改文字請改 `report_template.md`,數字會自動填入。
- `make_figures.py`:報告和 README 的圖(`figures/report_*.png`)。
- `make_flowchart.py`:流程圖(`figures/pipeline_en.png`)。
- `progress.py`:即時訓練進度頁面。
- `checks/`:驗證程式,`expected/` 是當時的統計比對輸出。
- `out/`:NumPy 版的訓練結果,約 150 MB,沒有放上 GitHub。重新訓練就會產生。

## 執行

需要 numpy 和 scipy。剛下載的專案可以直接執行 `torch_compare.py torch_results` 和 `torch_replication.py`;`compare.py`、`stress.py`、`make_figures.py`、`build_report.py` 要先有 `out/` 的訓練結果。`checks/` 裡用到原版模擬器的程式,還需要專案本身的套件。

```bash
python compare.py                              # 重建 RESULTS.md
python make_figures.py                         # 重畫報告的圖(需要 matplotlib)
python build_report.py                         # 重建 REPORT.md 和 REPORT.pdf(PDF 需要 Chrome 或 Edge)
python stress.py; python stress.py report      # 壓力測試
python progress.py                             # 即時進度,http://localhost:8765
python baselines.py noise                      # 簡單規則
python checks/gradcheck.py                     # 梯度檢查
python checks/verify_replay.py strategic 12 5 fixed  # 與修正後的專案逐筆比對(orig = 修正前的規則)
python checks/check_belief.py                  # 方向預測和懲罰
python checks/gradient_noise.py GRU 0 trained  # 每批資料的雜訊,比較降低雜訊的技巧(結果在 out/gradient_noise.csv)
python checks/check_tricks.py                  # 降低雜訊的訓練程式
python torch_compare.py torch_results          # PyTorch 和 NumPy 的結果比較
python torch_replication.py                    # 哪些結論在兩版都成立
python checks/check_long.py                    # 合併的模擬器和 10 倍訓練程式
python checks/check_torch.py                   # PyTorch 版和 NumPy 版算出相同結果(需要 PyTorch)
python checks/check_whales.py                  # 會變化的大戶
python checks/verify_stats.py noise 40 11      # 與原版統計比對
python checks/hidden_inventory.py strategic 60 # 隱藏的 20 lots
PY=python bash run_long.sh                     # 10 倍訓練,約 4 小時
MINUTES=660 bash cloud_train.sh run_long.sh    # 雲端(Linux),最多跑 11 小時
PY=python bash run_all.sh                      # 全部重新訓練,約 7 小時,會覆寫 out/
```

## 限制

- 模擬市場,不是真實資料。
- 每組只有 6 個 seed,而且做了很多項比較、沒有校正 p 值。p 在 0.01 到 0.05 之間的結果只算初步證據。
- 記憶模型是看到 GRU 表現好之後才加的後續實驗,不是事先規劃的。
- 混合市場中,每種市場的訓練量只有單獨訓練時的一半以下,兩者的報酬不能直接相比。
- strategic 的獲利主要來自跟著大戶抱庫存,比較像順勢交易。
