import argparse
import json
import math
import os
import numpy as np
from scipy.optimize import curve_fit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCALING_PRESETS = {
    "epoch_ai": {
        "label": "Epoch AI (2024)",
        "E": 1.8172,
        "A": 482.01,
        "B": 2085.43,
        "alpha": 0.3478,
        "beta": 0.3658,
    },
    "chinchilla": {
        "label": "Chinchilla (2022)",
        "E": 1.69,
        "A": 406.4,
        "B": 410.7,
        "alpha": 0.34,
        "beta": 0.28,
    },
}


def fit_fixed_beta(D: np.ndarray, y: np.ndarray, beta: float) -> dict:
    """Exact OLS fit for L(D) = L_inf + B * D^(-beta) with fixed beta."""
    x = np.power(D, -beta)
    n = len(D)
    X = np.column_stack([np.ones(n, dtype=np.float64), x])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    L_inf = float(coef[0])
    B = float(coef[1])

    pred = X @ coef
    resid = y - pred
    sse = float(np.sum(resid**2))
    dof = max(1, n - 2)
    s2 = sse / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    L_inf_se = float(math.sqrt(max(0.0, cov[0, 0])))
    B_se = float(math.sqrt(max(0.0, cov[1, 1])))

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / (ss_tot + 1e-12)
    rmse_nats = float(math.sqrt(sse / n))
    mae_ppl = float(np.mean(np.abs(np.exp(y) - np.exp(pred))))

    return {
        "L_inf": L_inf,
        "L_inf_se": L_inf_se,
        "ppl_inf": float(math.exp(L_inf)),
        "B": B,
        "B_se": B_se,
        "beta": float(beta),
        "n_points": int(n),
        "r2": r2,
        "rmse_nats": rmse_nats,
        "mae_ppl": mae_ppl,
    }


def fit_free_beta_diagnostic(D: np.ndarray, y: np.ndarray) -> dict:
    """Free-beta power-law fit L_inf + B * D^(-beta) as a collinearity diagnostic."""
    fn = lambda d, L0, B, b: L0 + B * np.power(d, -b)
    p0_list = [
        [2.8, 1000.0, 0.35],
        [3.0, 5000.0, 0.45],
        [2.5, 200.0, 0.28],
    ]
    bounds = ([0.5, 1e-2, 0.05], [3.5, 1e9, 1.5])
    best_popt, best_pcov, best_sse = None, None, float("inf")
    for p0 in p0_list:
        try:
            popt, pcov = curve_fit(fn, D, y, p0=p0, bounds=bounds, maxfev=50000)
            pred = fn(D, *popt)
            sse = float(np.sum((y - pred) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_popt = popt
                best_pcov = pcov
        except Exception:
            continue
    if best_popt is None:
        return {"failed": True}

    perr = np.sqrt(np.maximum(np.diag(best_pcov), 0.0))
    perr = np.where(np.isfinite(perr), perr, 0.0)
    rmse_nats = float(math.sqrt(best_sse / len(D)))
    return {
        "L_inf": float(best_popt[0]),
        "L_inf_se": float(perr[0]),
        "ppl_inf": float(math.exp(best_popt[0])),
        "B": float(best_popt[1]),
        "B_se": float(perr[1]),
        "beta": float(best_popt[2]),
        "beta_se": float(perr[2]),
        "rmse_nats": rmse_nats,
    }


def find_observed_crossover(
    steps_base: np.ndarray,
    y_base: np.ndarray,
    steps_run: np.ndarray,
    y_run: np.ndarray,
    tokens_per_step: int,
) -> dict | None:
    """Find the last upward zero-crossing where y_run - y_base goes from <= 0 to > 0."""
    base_map = {int(s): float(y) for s, y in zip(steps_base, y_base)}
    run_map = {int(s): float(y) for s, y in zip(steps_run, y_run)}
    shared = sorted(set(base_map.keys()) & set(run_map.keys()))
    last_cross = None
    for i in range(len(shared) - 1):
        s1, s2 = shared[i], shared[i + 1]
        d1 = run_map[s1] - base_map[s1]
        d2 = run_map[s2] - base_map[s2]
        if d1 <= 0.0 and d2 > 0.0:
            frac = (-d1) / (d2 - d1 + 1e-12)
            s_cross = float(s1 + frac * (s2 - s1))
            last_cross = {
                "step": s_cross,
                "tokens_M": s_cross * tokens_per_step / 1e6,
                "bracket_steps": [s1, s2],
            }
    return last_cross


def implied_n_eff(N_base: float, delta_L_inf: float, A: float, alpha: float) -> float | None:
    """Invert A * (N_eff^(-alpha) - N_base^(-alpha)) = delta_L_inf."""
    rhs = (N_base ** (-alpha)) + (delta_L_inf / A)
    if rhs <= 0.0:
        return None
    return float(rhs ** (-1.0 / alpha))


def theoretical_param_gap(N_base: float, N_run: float, A: float, alpha: float) -> float:
    return float(A * (N_run ** (-alpha) - N_base ** (-alpha)))


def compute_optimal_D(N: float, A: float, B: float, alpha: float, beta: float) -> float:
    return float(((beta * B) / (alpha * A)) ** (1.0 / beta) * (N ** (alpha / beta)))


def compute_iso_metrics(
    base_run: dict,
    run: dict,
    N_total: int,
    N_emb: int,
) -> dict:
    """Compare run's final val_loss against baseline at iso-linear-FLOP and iso-wall-clock."""
    N_bb = N_total - N_emb
    freeze_mode = str(run.get("freeze", "none"))
    if freeze_mode.startswith("both"):
        # Frozen tied emb+head saves weight-gradient matmul (2*N_emb) out of 6*N_total
        flop_ratio = (6.0 * N_bb + 4.0 * N_emb) / (6.0 * N_total)
    elif freeze_mode in ("emb", "head", "head_ls"):
        flop_ratio = (6.0 * N_bb + 5.0 * N_emb) / (6.0 * N_total)
    else:
        flop_ratio = 1.0

    base_hist = base_run["history"]
    base_steps = np.array([h["step"] for h in base_hist], dtype=np.float64)
    base_losses = np.array([h["val_loss"] for h in base_hist], dtype=np.float64)
    base_times = np.array([h["elapsed_s"] for h in base_hist], dtype=np.float64)

    run_hist = run["history"]
    run_max_step = float(run_hist[-1]["step"])
    run_final_loss = float(run_hist[-1]["val_loss"])
    run_time = float(run.get("total_time_s", run_hist[-1]["elapsed_s"]))

    iso_flop_step = run_max_step * flop_ratio
    base_at_iso_flop = float(np.interp(iso_flop_step, base_steps, base_losses))
    base_at_iso_time = float(np.interp(run_time, base_times, base_losses))

    return {
        "linear_flop_ratio": float(flop_ratio),
        "flop_savings_pct": float(100.0 * (1.0 - flop_ratio)),
        "iso_flop_base_step": float(iso_flop_step),
        "base_loss_at_iso_flop": base_at_iso_flop,
        "gap_at_iso_flop": float(run_final_loss - base_at_iso_flop),
        "run_time_s": run_time,
        "base_loss_at_iso_time": base_at_iso_time,
        "gap_at_iso_time": float(run_final_loss - base_at_iso_time),
    }


def build_extrapolation(
    fits_s2k: dict,
    run_names: list[str],
    baseline: str,
    tokens_per_step: int,
) -> dict:
    horizons = [3500, 10000, 13068, 18414, 25991, 31547, "inf"]
    out = {}
    for law_key in ("epoch_ai", "chinchilla"):
        beta = SCALING_PRESETS[law_key]["beta"]
        rows = []
        for h in horizons:
            row = {"step": h, "tokens_M": None if h == "inf" else float(h * tokens_per_step / 1e6), "runs": {}}
            base_fit = fits_s2k[law_key][baseline]
            if h == "inf":
                base_loss = base_fit["L_inf"]
            else:
                D = float(h * tokens_per_step)
                base_loss = base_fit["L_inf"] + base_fit["B"] * (D ** (-beta))
            for rname in run_names:
                rf = fits_s2k[law_key][rname]
                if h == "inf":
                    loss = rf["L_inf"]
                else:
                    D = float(h * tokens_per_step)
                    loss = rf["L_inf"] + rf["B"] * (D ** (-beta))
                row["runs"][rname] = {
                    "loss": float(loss),
                    "ppl": float(math.exp(loss)),
                    "gap_vs_base": float(loss - base_loss),
                }
            rows.append(row)
        out[law_key] = rows
    return out


def make_plot(
    data: dict,
    run_names: list[str],
    baseline: str,
    fits_s2k: dict,
    tokens_per_step: int,
    N_total: int,
    N_emb: int,
    out_png: str,
):
    palette = ["#1f77b4", "#9467bd", "#ff7f0e", "#2ca02c", "#d62728", "#8c564b"]
    colors = {r: palette[i % len(palette)] for i, r in enumerate(run_names)}

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), dpi=150)

    D_grid_M = np.geomspace(3.0, 1200.0, 400)
    D_grid = D_grid_M * 1e6
    beta_ep = SCALING_PRESETS["epoch_ai"]["beta"]
    beta_ch = SCALING_PRESETS["chinchilla"]["beta"]

    # Panel 1: Val Loss vs Tokens (M) + Epoch AI fixed-beta fit (s >= 2000)
    ax = axes[0]
    for rname in run_names:
        hist = data[rname]["history"]
        D_m = np.array([h["step"] * tokens_per_step / 1e6 for h in hist], dtype=np.float64)
        y = np.array([h["val_loss"] for h in hist], dtype=np.float64)
        c = colors[rname]
        ax.scatter(D_m, y, s=12, alpha=0.45, color=c, label=f"{rname} (obs)")

        rf = fits_s2k["epoch_ai"][rname]
        y_fit = rf["L_inf"] + rf["B"] * np.power(D_grid, -beta_ep)
        ax.plot(D_grid_M, y_fit, color=c, lw=2.0, label=f"{rname} fit (L_inf={rf['L_inf']:.3f})")
        ax.axhline(rf["L_inf"], color=c, ls=":", lw=1.1, alpha=0.75)

    ax.axvline(10000 * tokens_per_step / 1e6, color="gray", ls="-.", lw=1.1, alpha=0.7, label="10k steps (327.7M)")
    opt_D_ep = compute_optimal_D(
        N_total,
        SCALING_PRESETS["epoch_ai"]["A"],
        SCALING_PRESETS["epoch_ai"]["B"],
        SCALING_PRESETS["epoch_ai"]["alpha"],
        SCALING_PRESETS["epoch_ai"]["beta"],
    )
    ax.axvline(opt_D_ep / 1e6, color="black", ls="--", lw=1.1, alpha=0.65, label=f"Epoch AI opt D ({opt_D_ep/1e6:.0f}M)")
    ax.set_xscale("log")
    ax.set_ylim(2.7, 7.3)
    ax.set_xlabel("Training Tokens D (Millions, log scale)")
    ax.set_ylabel("Validation Loss (nats)")
    ax.set_title(f"Fixed-beta (Epoch AI beta={beta_ep}) Fit & Extrapolation")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, ncol=1, loc="upper right")

    # Panel 2: Loss Gap (run - baseline) vs Tokens (M)
    ax = axes[1]
    base_hist = {h["step"]: h["val_loss"] for h in data[baseline]["history"]}
    bf = fits_s2k["epoch_ai"][baseline]
    base_curve = bf["L_inf"] + bf["B"] * np.power(D_grid, -beta_ep)

    non_base = [r for r in run_names if r != baseline]
    for rname in non_base:
        hist = data[rname]["history"]
        shared_s = [h["step"] for h in hist if h["step"] in base_hist]
        D_m = np.array([s * tokens_per_step / 1e6 for s in shared_s], dtype=np.float64)
        gap_obs = np.array([next(h["val_loss"] for h in hist if h["step"] == s) - base_hist[s] for s in shared_s])
        c = colors[rname]
        ax.scatter(D_m, gap_obs, s=12, alpha=0.45, color=c, label=f"{rname} - {baseline} (obs)")

        rf = fits_s2k["epoch_ai"][rname]
        run_curve = rf["L_inf"] + rf["B"] * np.power(D_grid, -beta_ep)
        ax.plot(D_grid_M, run_curve - base_curve, color=c, lw=2.0, label=f"{rname} gap (fit)")

    N_bb = N_total - N_emb
    th_ep = theoretical_param_gap(N_total, N_bb, SCALING_PRESETS["epoch_ai"]["A"], SCALING_PRESETS["epoch_ai"]["alpha"])
    th_ch = theoretical_param_gap(N_total, N_bb, SCALING_PRESETS["chinchilla"]["A"], SCALING_PRESETS["chinchilla"]["alpha"])
    ax.axhline(0.0, color="black", lw=1.0)
    ax.axhline(th_ep, color="#d62728", ls="--", lw=1.2, alpha=0.8, label=f"Epoch AI 22M vs 38.8M (+{th_ep:.4f})")
    ax.axhline(th_ch, color="#2ca02c", ls=":", lw=1.2, alpha=0.8, label=f"Chinchilla 22M vs 38.8M (+{th_ch:.4f})")
    ax.axvline(10000 * tokens_per_step / 1e6, color="gray", ls="-.", lw=1.1, alpha=0.7)
    ax.set_xscale("log")
    ax.set_ylim(-1.45, 0.35)
    ax.set_xlabel("Training Tokens D (Millions, log scale)")
    ax.set_ylabel(f"Val Loss Gap vs {baseline} (nats)")
    ax.set_title("Loss Gap Evolution & Theoretical Capacity Ceiling")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel 3: Asymptotic Delta L_inf (s >= 2000) under Epoch AI vs Chinchilla fixed beta
    ax = axes[2]
    x_pos = np.arange(len(non_base))
    width = 0.34
    ep_vals = [fits_s2k["epoch_ai"][r]["L_inf"] - fits_s2k["epoch_ai"][baseline]["L_inf"] for r in non_base]
    ep_errs = [
        math.sqrt(fits_s2k["epoch_ai"][r]["L_inf_se"] ** 2 + fits_s2k["epoch_ai"][baseline]["L_inf_se"] ** 2)
        for r in non_base
    ]
    ch_vals = [fits_s2k["chinchilla"][r]["L_inf"] - fits_s2k["chinchilla"][baseline]["L_inf"] for r in non_base]
    ch_errs = [
        math.sqrt(fits_s2k["chinchilla"][r]["L_inf_se"] ** 2 + fits_s2k["chinchilla"][baseline]["L_inf_se"] ** 2)
        for r in non_base
    ]

    b1 = ax.bar(x_pos - width / 2, ep_vals, width, yerr=ep_errs, capsize=4, color="#4c72b0", label=f"Epoch AI (beta={beta_ep})")
    b2 = ax.bar(x_pos + width / 2, ch_vals, width, yerr=ch_errs, capsize=4, color="#dd8452", label=f"Chinchilla (beta={beta_ch})")
    ax.axhline(th_ep, color="#4c72b0", ls="--", lw=1.3, alpha=0.85, label=f"Epoch AI theory (+{th_ep:.4f})")
    ax.axhline(th_ch, color="#dd8452", ls=":", lw=1.4, alpha=0.9, label=f"Chinchilla theory (+{th_ch:.4f})")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:+.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(non_base, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel(f"Asymptotic Gap Delta L_inf vs {baseline} (nats)")
    ax.set_title("Fitted Asymptotic Capacity Gap (s >= 2000)")
    ax.set_ylim(0.0, max(ep_vals + ch_vals + [th_ep, th_ch]) * 1.25)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_json", type=str, default="artifacts/results/llm_results.json")
    parser.add_argument("--baseline", type=str, default="e2e")
    parser.add_argument("--tokens_per_step", type=int, default=32768)
    parser.add_argument("--out_json", type=str, default="artifacts/results/curve_fit.json")
    parser.add_argument("--out_png", type=str, default="artifacts/results/curve_fit.png")
    args = parser.parse_args()

    with open(args.results_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.baseline not in data:
        raise KeyError(f"Baseline '{args.baseline}' not found in {args.results_json}. Keys: {list(data.keys())}")

    run_names = list(data.keys())
    base_run = data[args.baseline]
    N_total = int(base_run["n_trainable"])
    # Tied embedding+head size: infer from a frozen run if available, else 16384 * 1024
    N_emb = 16384 * 1024
    for rname in run_names:
        if rname != args.baseline and data[rname].get("freeze", "").startswith("both"):
            N_bb_inferred = int(data[rname]["n_trainable"]) - (1 if data[rname].get("final_logit_scale") is not None else 0)
            N_emb = N_total - N_bb_inferred
            break
    N_backbone = N_total - N_emb

    base_steps = np.array([h["step"] for h in base_run["history"]], dtype=np.float64)
    base_losses = np.array([h["val_loss"] for h in base_run["history"]], dtype=np.float64)

    # 1. Run summaries (observed, crossover, iso-FLOP, iso-time)
    run_summaries = {}
    for rname in run_names:
        r = data[rname]
        hist = r["history"]
        steps = np.array([h["step"] for h in hist], dtype=np.float64)
        losses = np.array([h["val_loss"] for h in hist], dtype=np.float64)
        D_final = float(steps[-1] * args.tokens_per_step)
        n_train = int(r["n_trainable"])
        entry = {
            "alpha": r.get("alpha"),
            "freeze": r.get("freeze"),
            "n_trainable": n_train,
            "max_step": int(steps[-1]),
            "D_final_tokens": D_final,
            "D_over_N_trainable": float(D_final / n_train),
            "D_over_N_total": float(D_final / N_total),
            "final_val_loss": float(losses[-1]),
            "final_val_ppl": float(math.exp(losses[-1])),
            "gap_vs_base_final": float(losses[-1] - base_losses[-1]),
            "total_time_s": float(r.get("total_time_s", hist[-1]["elapsed_s"])),
            "peak_vram_gb": r.get("peak_vram_gb"),
        }
        if rname != args.baseline:
            entry["crossover"] = find_observed_crossover(base_steps, base_losses, steps, losses, args.tokens_per_step)
            entry["iso_metrics"] = compute_iso_metrics(base_run, r, N_total, N_emb)
        run_summaries[rname] = entry

    # 2. Fixed-beta fits across tail windows (s >= 2000 and s >= 3000)
    fixed_beta_fits = {}
    for min_step in (2000, 3000):
        win_key = f"s>={min_step}"
        fixed_beta_fits[win_key] = {}
        for law_key, preset in SCALING_PRESETS.items():
            beta = preset["beta"]
            law_res = {}
            for rname in run_names:
                hist = data[rname]["history"]
                steps = np.array([h["step"] for h in hist], dtype=np.float64)
                losses = np.array([h["val_loss"] for h in hist], dtype=np.float64)
                mask = steps >= min_step
                D = steps[mask] * args.tokens_per_step
                y = losses[mask]
                law_res[rname] = fit_fixed_beta(D, y, beta)

            base_fit = law_res[args.baseline]
            for rname in run_names:
                if rname == args.baseline:
                    law_res[rname]["delta_L_inf"] = 0.0
                    law_res[rname]["delta_L_inf_se"] = 0.0
                    law_res[rname]["B_change_pct"] = 0.0
                    law_res[rname]["implied_N_eff"] = float(N_total)
                else:
                    rf = law_res[rname]
                    dL = rf["L_inf"] - base_fit["L_inf"]
                    dL_se = math.sqrt(rf["L_inf_se"] ** 2 + base_fit["L_inf_se"] ** 2)
                    rf["delta_L_inf"] = float(dL)
                    rf["delta_L_inf_se"] = float(dL_se)
                    rf["B_change_pct"] = float(100.0 * (rf["B"] - base_fit["B"]) / base_fit["B"])
                    rf["implied_N_eff"] = implied_n_eff(N_total, dL, preset["A"], preset["alpha"])
            fixed_beta_fits[win_key][law_key] = law_res

    # 3. Free-beta collinearity diagnostic
    free_beta_diag = {}
    for min_step in (1000, 2000, 3000):
        win_key = f"s>={min_step}"
        free_beta_diag[win_key] = {}
        for rname in run_names:
            hist = data[rname]["history"]
            steps = np.array([h["step"] for h in hist], dtype=np.float64)
            losses = np.array([h["val_loss"] for h in hist], dtype=np.float64)
            mask = steps >= min_step
            D = steps[mask] * args.tokens_per_step
            y = losses[mask]
            free_beta_diag[win_key][rname] = fit_free_beta_diagnostic(D, y)

    # 4. Reference theoretical numbers from Chinchilla & Epoch AI
    theory = {}
    for law_key, p in SCALING_PRESETS.items():
        D_opt_tot = compute_optimal_D(N_total, p["A"], p["B"], p["alpha"], p["beta"])
        D_opt_bb = compute_optimal_D(N_backbone, p["A"], p["B"], p["alpha"], p["beta"])
        theory[law_key] = {
            "params": p,
            "theoretical_param_gap_bb_vs_total": theoretical_param_gap(N_total, N_backbone, p["A"], p["alpha"]),
            "optimal_D_total_M": D_opt_tot / 1e6,
            "optimal_steps_total": D_opt_tot / args.tokens_per_step,
            "optimal_tok_per_param_total": D_opt_tot / N_total,
            "optimal_D_backbone_M": D_opt_bb / 1e6,
            "optimal_steps_backbone": D_opt_bb / args.tokens_per_step,
            "optimal_tok_per_param_backbone": D_opt_bb / N_backbone,
        }

    extrapolation = build_extrapolation(fixed_beta_fits["s>=2000"], run_names, args.baseline, args.tokens_per_step)

    out_payload = {
        "metadata": {
            "results_json": args.results_json,
            "baseline": args.baseline,
            "tokens_per_step": args.tokens_per_step,
            "N_total": N_total,
            "N_backbone": N_backbone,
            "N_emb": N_emb,
        },
        "theory": theory,
        "run_summaries": run_summaries,
        "fixed_beta_fits": fixed_beta_fits,
        "free_beta_diagnostic": free_beta_diag,
        "extrapolation_s2000": extrapolation,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    make_plot(data, run_names, args.baseline, fixed_beta_fits["s>=2000"], args.tokens_per_step, N_total, N_emb, args.out_png)

    # Print summary
    print(f"N_total={N_total:,} | N_backbone={N_backbone:,} | N_emb={N_emb:,} ({100*N_emb/N_total:.2f}%)")
    print("\n=== Observed 10k-Step Summary & Iso-Compute ===")
    for rname in run_names:
        s = run_summaries[rname]
        if rname == args.baseline:
            print(
                f"  {rname:26s} | loss={s['final_val_loss']:.4f} (PPL={s['final_val_ppl']:5.2f}) | "
                f"D/N={s['D_over_N_trainable']:.2f} | time={s['total_time_s']:.0f}s"
            )
        else:
            cr = s["crossover"]
            cr_str = f"step {cr['step']:.0f} ({cr['tokens_M']:.1f}M)" if cr else "None"
            iso = s["iso_metrics"]
            print(
                f"  {rname:26s} | loss={s['final_val_loss']:.4f} (PPL={s['final_val_ppl']:5.2f}, gap={s['gap_vs_base_final']:+.4f}) | "
                f"cross={cr_str} | isoFLOP={iso['gap_at_iso_flop']:+.4f} | isoTime={iso['gap_at_iso_time']:+.4f}"
            )

    for win_key in ("s>=2000", "s>=3000"):
        print(f"\n=== Fixed-Beta Fits ({win_key}) ===")
        for law_key, preset in SCALING_PRESETS.items():
            th_gap = theory[law_key]["theoretical_param_gap_bb_vs_total"]
            print(f"  [{preset['label']} beta={preset['beta']}] (Theory 22M vs 38.8M gap = +{th_gap:.4f} nats)")
            for rname in run_names:
                rf = fixed_beta_fits[win_key][law_key][rname]
                neff_m = f"{rf['implied_N_eff']/1e6:.2f}M" if rf["implied_N_eff"] is not None else "N/A"
                print(
                    f"    {rname:26s} | L_inf={rf['L_inf']:.4f}+/-{rf['L_inf_se']:.4f} (PPL={rf['ppl_inf']:5.2f}) | "
                    f"dL_inf={rf['delta_L_inf']:+.4f}+/-{rf['delta_L_inf_se']:.4f} | "
                    f"B={rf['B']:6.1f} ({rf['B_change_pct']:+5.1f}%) | N_eff={neff_m:>6s} | RMSE={rf['rmse_nats']:.4f}"
                )

    print("\n=== Extrapolation (s>=2000, Epoch AI beta=0.3658) ===")
    for row in extrapolation["epoch_ai"]:
        st = str(row["step"])
        tok = f"{row['tokens_M']:.0f}M" if row["tokens_M"] is not None else "inf"
        parts = [f"{r}:{row['runs'][r]['loss']:.4f}({row['runs'][r]['gap_vs_base']:+.4f})" for r in run_names]
        print(f"  step={st:>6s} ({tok:>6s}) | " + " | ".join(parts))

    print(f"\nSaved {args.out_json} and {args.out_png}")


if __name__ == "__main__":
    main()
