# Statistical Token-to-Hidden-State Mapping (JEPA Encoder & LLM LM Head)

Purely statistical (no jointly-trained predictor) token-level mappings into a 2048-dim hidden state space (32k ByteLevel BPE, `seq_len=1024`, pure `bfloat16`), evaluated as both frozen LLM Embedding/LM Head and frozen JEPA Predictor target space.

## Quick Start on Google Colab (TPU v5e-1)
Open `colab_tpu_v5e.ipynb` in Google Colab, select **TPU v5e-1** runtime, and run all cells. The notebook automatically:
1. Clones `https://github.com/GarD0m/K3.git`
2. Downloads `openbmb/Ultra-FineWeb-L3` (`data/ultrafineweb_en_l3/multi_style/part-00000-...parquet`)
3. Trains 32k BPE & encodes Train/Val splits (`src/prep_data.py`)
4. Builds 5 statistical matrices (`spmi_svd`, `multi_horizon_svd`, `hellinger_svd`, `cca_svd`, `random_ortho`) (`src/build_stats.py`)
5. Runs geometry diagnostics (`src/analyze_geometry.py`), Frozen LLM benchmarks (`src/train_llm.py`), Pure JEPA Predictor benchmarks (`src/train_jepa.py`), and plots (`src/plot_results.py`).
