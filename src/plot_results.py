import json
import os
import matplotlib.pyplot as plt
import numpy as np


def plot_llm_curves(llm_json: str, out_png: str):
    with open(llm_json) as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    core_keys = [
        "e2e_tied",
        "e2e_untied",
        "random_ortho_both_frozen",
        "spmi_svd_both_frozen",
        "multi_horizon_svd_both_frozen",
        "hellinger_svd_both_frozen",
        "cca_svd_both_frozen",
    ]
    for k in core_keys:
        if k not in data:
            continue
        hist = data[k]["history"]
        steps = [h["step"] for h in hist]
        ppls = [h["val_ppl"] for h in hist]
        ax1.plot(steps, ppls, marker="o", label=f"{k} ({ppls[-1]:.1f})")

    ax1.set_title("LLM Validation PPL (Core Comparison)")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Validation PPL (log scale)")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    # Bar chart of final Val PPL for all runs
    names = list(data.keys())
    ppls = [data[k]["final_val_ppl"] for k in names]
    y_pos = np.arange(len(names))
    colors = ["#2ca02c" if "e2e" in k else ("#7f7f7f" if "random" in k else "#1f77b4") for k in names]
    bars = ax2.barh(y_pos, ppls, color=colors)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Final Validation PPL (lower is better)")
    ax2.set_title("Final Val PPL Across Frozen & Ablation Runs")
    ax2.grid(True, axis="x", alpha=0.3)
    for bar, v in zip(bars, ppls):
        ax2.text(v + max(ppls) * 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved {out_png}")


def plot_jepa_comparison(jepa_json: str, out_png: str):
    with open(jepa_json) as f:
        data = json.load(f)

    names = list(data.keys())
    r2s = [data[k]["final_r2"] for k in names]
    r10s = [data[k]["recall_10"] * 100 for k in names]
    zero_ppls = [data[k]["zero_param_readout_ppl"] for k in names]
    adapt_ppls = [data[k]["linear_adapter_readout_ppl"] for k in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    axes[0].bar(names, r2s, color="#1f77b4")
    axes[0].set_title("JEPA Predictor Val R^2 (Higher is Better)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(r2s):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

    axes[1].bar(names, r10s, color="#ff7f0e")
    axes[1].set_title("Zero-Shot Token Recall@10 (%)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(r10s):
        axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)

    x = np.arange(len(names))
    w = 0.35
    axes[2].bar(x - w / 2, zero_ppls, width=w, label="Zero-Param Readout", color="#9467bd")
    axes[2].bar(x + w / 2, adapt_ppls, width=w, label="Linear Adapter Readout", color="#2ca02c")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=25)
    axes[2].set_yscale("log")
    axes[2].set_title("Frozen-Predictor Readout Val PPL (Log)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved {out_png}")


if __name__ == "__main__":
    if os.path.exists("artifacts/results/llm_results.json"):
        plot_llm_curves("artifacts/results/llm_results.json", "artifacts/results/llm_curves.png")
    if os.path.exists("artifacts/results/jepa_results.json"):
        plot_jepa_comparison("artifacts/results/jepa_results.json", "artifacts/results/jepa_comparison.png")
