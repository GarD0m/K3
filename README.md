# 對稱統計式 Token-to-Hidden-State 映射研究（16K Vocab · 1B Streaming · Paradigmatic Gram Tied）

本專案研究**純統計且 Encode = Decode 共用同一個矩陣（Tied）**的 Token-to-Hidden-State 映射：從 **1B tokens** 串流語料統計建構 `16384 → 1024` 的靜態表徵矩陣，並將其凍結作為 **Tied LLM Embedding / LM Head** 或 **JEPA Predictor 目標空間**，只訓練中間的 **簡化版 SmolLM3 骨幹網路**（`src/smollm3.py`，8 層，`hidden_size=512, intermediate_size=1280, GQA 8/2, NoPE+RoPE interval=4, rope_theta=5M, SwiGLU, RMSNorm`）。

---

## 一、8K / 60M 1000-step 實驗結論與方法精簡

在上一輪 8K vocab、60M tokens 統計的 1000-step LLM 基準測試（`artifacts/results/llm_results.json`）中：

| 方法 | 類別 | Final Val PPL (1000 steps) |
| :--- | :--- | :---: |
| **`e2e_tied`** | 全訓練基準 (Tied) | **56.47** |
| **`gram_spmi_svd_tied_frozen`** | **二階 Paradigmatic Gram** | **59.53**（僅差端到端訓練 3.06 PPL！） |
| `sym_multi_horizon_svd_tied_frozen` | 一階對稱多步長 PPMI | 63.30 |
| `sym_spmi_svd_tied_frozen` | 一階對稱單步 PPMI | 66.40 |
| `sym_hellinger_svd_tied_frozen` | 一階對稱 Hellinger | 69.86 |
| `sym_sgns_ppmi_svd_tied_frozen` | 一階對稱 Shifted PPMI | 81.19 |
| `sym_cca_svd_tied_frozen` | 一階對稱譜正規化 | 121.10 |

**關鍵發現**：
1. **Zero-shot Bigram PPL 與有 Transformer 後的表現呈反向關係**：一階對稱方法只讓「常相鄰的詞」靠近，而 **`gram_spmi_svd`（二階 Gram $M M^T$）** 讓「上下文分佈相似（可互換）的詞」靠近，使中間 6 層 Transformer 更容易做抽象組合，直接以 **59.53** 逼近全訓練 `e2e_tied`（56.47）。
2. **因此已移除所有一階低效模式與對照組**，全面升級為 **16K Vocab (`16384`) + 1B-token 串流統計**，聚焦於更強的 **4 組 Paradigmatic Gram Tied 方法**。

---

## 二、四種 Paradigmatic Gram Tied 統計方法（`src/build_stats.py`、`src/methods.py`）

所有方法皆嚴格滿足 **`V == U`**，在預設 $\alpha = 0.5$ 下 **Encode（$E = U S^{0.5}$）與 Decode（$W_{\text{head}} = V S^{0.5}$）為完全相同的矩陣**。

| 方法名稱 | 方向性與幾何意義 | 數學建構方式 |
| :--- | :--- | :--- |
| **`fwd`** | 單步前向 Gram ($M_1 M_1^T$) | 對 $M_1 = \text{SPMI}(C_1, \beta=0.75)$ 取左奇異空間 $U, S$（$V = U$） |
| **`bwd`** | 單步反向 Gram ($M_1^T M_1$) | 對 $M_1 = \text{SPMI}(C_1, \beta=0.75)$ 取右奇異空間 $V, S$（LM Head 對齊） |
| **`bi`** | 單步雙向 Gram | 對水平拼接 $[\text{SPMI}(C_1), \text{SPMI}(C_1^T)]$ 取左奇異空間 $U, S$ |
| **`bi_multi`** | 多步長雙向 Gram ($\delta \in \{1,2,4,8\}$) | 對多步長衰減雙向拼接 $[\text{SPMI}(C_{\text{multi}}), \text{SPMI}(C_{\text{multi}}^T)]$ 取左奇異空間 $U, S$ |

---

## 三、執行模式

### 1. LLM 訓練：初始化與凍結正交控制（`src/train_llm.py`）
- **初始化 (`--init`)**：`random`、`fwd`、`bwd`、`bi`、`bi_multi`
- **凍結策略 (`--freeze`)**：`none`（可訓練）、`both`（凍結 Embedding 與 Head）、`both_ls`（凍結兩者＋可訓練 `logit_scale`）、`emb`（僅凍結 Embedding）、`head`（僅凍結 Head）、`head_ls`（僅凍結 Head＋可訓練 `logit_scale`）
- **奇異值與正規化調整**：`--alpha`（奇異值冪次 $S^{\alpha}$，預設 `0.5`）、`--row_norm`（`none` / `p0.5` / `full`）
- **其他正交選項**：`--untied`（解除權重共用）、`--run_all`（跑完整核心比較）

```bash
# 全訓練 Tied 基準 -> e2e
python -u src/train_llm.py --init random --freeze none

# 凍結統計 Tied -> bi_multi_frz
python -u src/train_llm.py --init bi_multi --freeze both

# 僅統計初始化、不凍結（RMS=0.02）-> bi_multi_init
python -u src/train_llm.py --init bi_multi --freeze none

# 奇異值塑形 + 行正規化 -> bi_multi_frz_a0.85_rnfull
python -u src/train_llm.py --init bi_multi --freeze both --alpha 0.85 --row_norm full
```

### 2. Pure JEPA Predictor（`src/train_jepa.py`）
- `--mode`: `all`、`fwd`、`bwd`、`bi`、`bi_multi`

---

## 四、16K Vocab + 1B Streaming 建構指令

```bash
# 1. 訓練 16K BPE 分詞器並編碼 val.bin（跳過寫入 2GB stats_train.bin）
python -u src/prep_data.py --vocab_size 16384 --skip_stats_bin --overwrite

# 2. 直接從 HuggingFace 串流 1B tokens 建構 4 組 Gram 統計矩陣（O(1) 磁碟空間）
python -u src/build_stats.py --vocab_size 16384 --stream_tokens 1000000000

# 3. 幾何診斷與快速驗證
python -u src/analyze_geometry.py
python -u src/train_llm.py --smoke_test
```
