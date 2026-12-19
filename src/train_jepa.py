import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from device_utils import autocast_ctx, empty_cache, get_device_info, get_peak_mem_gb, mark_step, reset_peak_mem, set_seed
from methods import ROW_NORM_MODES, STAT_METHOD_NAMES, make_run_name
from models import JEPAPredictorModel
from stats_utils import load_stat_matrices
from stream_data import StreamingTokenBatcher, get_multi_style_shards


class LocalMemmapBatcher:
    def __init__(self, bin_path: str, batch_size: int, seq_len: int, seed: int = 42):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    def next_batch(self, device):
        ix = self.rng.integers(0, len(self.data) - self.seq_len - 1, size=self.batch_size)
        x = np.stack([self.data[i : i + self.seq_len] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.seq_len] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    def close(self):
        return


def lr_schedule(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    return max_lr


@torch.no_grad()
def evaluate_jepa(
    model: JEPAPredictorModel,
    W_head: torch.Tensor,
    unigram_logp: torch.Tensor,
    val_data: np.ndarray,
    seq_len: int,
    device,
    backend: str,
    amp_dtype: torch.dtype,
    num_tokens: int = 100_000,
    eos_id: int = 0,
):
    model.eval()
    eval_bs = 8 if backend == "tpu" else 2
    n_seqs = max(eval_bs, (num_tokens // seq_len // eval_bs) * eval_bs)
    stride = (len(val_data) - seq_len - 1) // n_seqs

    E_cpu_norm = F.normalize(model.emb.weight.detach().cpu().float(), dim=-1)
    E_norm = E_cpu_norm.to(device=device, dtype=amp_dtype)
    W_bf16 = W_head.to(device=device, dtype=amp_dtype)
    b_dev = unigram_logp.to(device=device, dtype=amp_dtype)

    all_pred_norm_cpu = []
    all_tgt_norm_cpu = []
    all_y_cpu = []

    for start_idx in range(0, n_seqs, eval_bs):
        end_idx = start_idx + eval_bs
        xs, ys = [], []
        for s in range(start_idx, end_idx):
            pos = s * stride
            xs.append(val_data[pos : pos + seq_len])
            ys.append(val_data[pos + 1 : pos + 1 + seq_len])
        x_cpu = torch.from_numpy(np.stack(xs).astype(np.int64))
        y_cpu = torch.from_numpy(np.stack(ys).astype(np.int64))
        x = x_cpu.to(device)
        with autocast_ctx(backend, amp_dtype):
            pred_h, _, _ = model(x)
            pred_norm_dev = F.normalize(pred_h, dim=-1)
        mark_step(backend)

        mask = (x_cpu != eos_id).reshape(-1)
        pred_flat = pred_norm_dev.cpu().reshape(-1, pred_h.size(-1))[mask]
        y_flat = y_cpu.reshape(-1)[mask]
        tgt_flat = E_cpu_norm[y_flat].to(amp_dtype)
        all_pred_norm_cpu.append(pred_flat)
        all_tgt_norm_cpu.append(tgt_flat)
        all_y_cpu.append(y_flat)

    pred_norm_cpu = torch.cat(all_pred_norm_cpu, dim=0)
    tgt_norm_cpu = torch.cat(all_tgt_norm_cpu, dim=0)
    y_all_cpu = torch.cat(all_y_cpu, dim=0)

    eval_chunk = 1024
    n_eval = (len(y_all_cpu) // eval_chunk) * eval_chunk
    pred_norm_cpu = pred_norm_cpu[:n_eval]
    tgt_norm_cpu = tgt_norm_cpu[:n_eval]
    y_all_cpu = y_all_cpu[:n_eval]

    cos_sim = (pred_norm_cpu.float() * tgt_norm_cpu.float()).sum(dim=-1).mean().item()
    mse = (pred_norm_cpu.float() - tgt_norm_cpu.float()).pow(2).sum(dim=-1).mean().item()
    tgt_mean = tgt_norm_cpu.float().mean(dim=0, keepdim=True)
    var_tgt = (tgt_norm_cpu.float() - tgt_mean).pow(2).sum(dim=-1).mean().item()
    r2 = 1.0 - (mse / max(var_tgt, 1e-12))

    # Recall@1, @5, @10 and Zero-parameter readout PPL with static chunk shapes on TPU/CUDA
    r1 = 0
    r5 = 0
    r10 = 0
    taus = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    ce_sums = [0.0 for _ in taus]

    for i in range(0, n_eval, eval_chunk):
        p_b = pred_norm_cpu[i : i + eval_chunk].to(device=device, dtype=amp_dtype)
        y_b = y_all_cpu[i : i + eval_chunk].to(device)
        sims = p_b @ E_norm.T
        top10 = torch.topk(sims, k=10, dim=-1).indices
        r1_b = (top10[:, :1] == y_b.unsqueeze(1)).any(dim=-1).sum()
        r5_b = (top10[:, :5] == y_b.unsqueeze(1)).any(dim=-1).sum()
        r10_b = (top10 == y_b.unsqueeze(1)).any(dim=-1).sum()

        dots = p_b @ W_bf16.T
        ce_bs = [F.cross_entropy(tau * dots + b_dev, y_b, reduction="sum") for tau in taus]
        mark_step(backend)

        r1 += r1_b.item()
        r5 += r5_b.item()
        r10 += r10_b.item()
        for ti, ce_b in enumerate(ce_bs):
            ce_sums[ti] += ce_b.item()

    best_zero_ppl = float("inf")
    best_tau = 1.0
    for tau, ce_sum in zip(taus, ce_sums):
        ppl = math.exp(min(ce_sum / n_eval, 50.0))
        if ppl < best_zero_ppl:
            best_zero_ppl = ppl
            best_tau = tau

    model.train()
    return {
        "r2": r2,
        "cos_sim": cos_sim,
        "mse": mse,
        "recall_1": r1 / n_eval,
        "recall_5": r5 / n_eval,
        "recall_10": r10 / n_eval,
        "zero_param_readout_ppl": best_zero_ppl,
        "zero_param_best_tau": best_tau,
    }


def fit_linear_adapter_readout(
    model: JEPAPredictorModel,
    W_head: torch.Tensor,
    unigram_logp: torch.Tensor,
    train_shards: list[str],
    tokenizer_path: str,
    val_data: np.ndarray,
    seq_len: int,
    device,
    backend: str,
    amp_dtype: torch.dtype,
    steps: int = 1000,
    micro_batch: int | None = None,
    grad_accum: int | None = None,
    local_bin: str | None = None,
):
    """Freeze JEPA Predictor AND W_head; fit ONLY a linear adapter (2048->2048) + scalar scale."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if micro_batch is None:
        micro_batch = 8 if backend == "tpu" else 2
    if grad_accum is None:
        grad_accum = 1 if backend == "tpu" else 2

    d = W_head.shape[1]
    adapter = nn.Linear(d, d, bias=False).to(device=device, dtype=amp_dtype)
    nn.init.eye_(adapter.weight)
    logit_scale = nn.Parameter(torch.tensor(4.0, device=device, dtype=amp_dtype))

    W_dev = W_head.to(device=device, dtype=amp_dtype)
    b_dev = unigram_logp.to(device=device, dtype=amp_dtype)

    opt = torch.optim.AdamW(
        [adapter.weight, logit_scale], lr=1e-3, eps=1e-6, weight_decay=1e-4, fused=(backend == "cuda")
    )
    if local_bin is not None:
        batcher = LocalMemmapBatcher(local_bin, micro_batch, seq_len, seed=123)
    else:
        batcher = StreamingTokenBatcher(train_shards, tokenizer_path, micro_batch, seq_len, seed=123, queue_size=16)

    try:
        for _ in tqdm(range(steps), desc="linear_adapter", leave=False, dynamic_ncols=True):
            opt.zero_grad(set_to_none=True)
            for micro_i in range(grad_accum):
                x, y = batcher.next_batch(device)
                with torch.no_grad():
                    with autocast_ctx(backend, amp_dtype):
                        pred_h, _, _ = model(x)
                    pred_norm = F.normalize(pred_h, dim=-1)
                with autocast_ctx(backend, amp_dtype):
                    mapped = adapter(pred_norm)
                    logits = logit_scale * (mapped @ W_dev.T) + b_dev
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / grad_accum
                loss.backward()
                if grad_accum > 1 and micro_i < grad_accum - 1:
                    mark_step(backend)
            opt.step()
            mark_step(backend)
    finally:
        batcher.close()

    # Evaluate on 100k val tokens with static batch size
    eval_bs = 4 if backend == "tpu" else 2
    n_seqs = max(eval_bs, (100_000 // seq_len // eval_bs) * eval_bs)
    stride = (len(val_data) - seq_len - 1) // n_seqs
    ce_sum = 0.0
    n_tok = 0
    with torch.no_grad():
        for start_idx in range(0, n_seqs, eval_bs):
            end_idx = start_idx + eval_bs
            xs, ys = [], []
            for s in range(start_idx, end_idx):
                pos = s * stride
                xs.append(val_data[pos : pos + seq_len])
                ys.append(val_data[pos + 1 : pos + 1 + seq_len])
            x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
            y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
            with autocast_ctx(backend, amp_dtype):
                pred_h, _, _ = model(x)
                pred_norm = F.normalize(pred_h, dim=-1)
                mapped = adapter(pred_norm)
                logits = logit_scale * (mapped @ W_dev.T) + b_dev
                ce_b = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
            mark_step(backend)
            ce_sum += ce_b.item()
            n_tok += y.numel()

    return math.exp(ce_sum / n_tok)


def run_jepa(
    run_name: str,
    stat_name: str,
    alpha: float,
    row_norm: str,
    train_shards: list[str],
    tokenizer_path: str,
    val_data: np.ndarray,
    steps: int,
    eval_every: int,
    micro_batch: int,
    seq_len: int,
    grad_accum: int,
    lr: float,
    device,
    backend: str,
    amp_dtype: torch.dtype,
    save_final: bool = True,
    save_every: int = 1000,
    ckpt_dir: str = "artifacts/checkpoints/jepa",
    local_bin: str | None = None,
    seed: int = 42,
):
    print(
        f"\n=== Running Pure JEPA Predictor: {run_name} "
        f"(stat={stat_name}, alpha={alpha:g}, row_norm={row_norm}, seed={seed}) ==="
    )
    empty_cache(backend)
    reset_peak_mem(backend)
    set_seed(seed)

    E, W_head, unigram_logp = load_stat_matrices(
        stat_name,
        alpha=alpha,
        normalize="rms",
        row_norm=row_norm,
    )
    model = JEPAPredictorModel(
        init_E=E,
        d_inner=512,
        n_layers=8,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1280,
        max_seq_len=seq_len,
    ).to(device=device, dtype=amp_dtype)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.05, fused=(backend == "cuda")
    )
    use_scaler = backend == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history = []
    t0 = time.time()
    warmup_steps = min(1000, max(1, steps // 50))
    if local_bin is not None:
        batcher = LocalMemmapBatcher(local_bin, micro_batch, seq_len, seed=seed)
    else:
        batcher = StreamingTokenBatcher(train_shards, tokenizer_path, micro_batch, seq_len, seed=seed)

    pbar = tqdm(range(steps), desc=f"jepa:{stat_name}", dynamic_ncols=True)
    try:
        for step in pbar:
            cur_lr = lr_schedule(step, steps, warmup_steps, lr, lr * 0.2)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            accum_cos_t = torch.zeros((), device=device, dtype=torch.float32)
            for micro_i in range(grad_accum):
                x, y = batcher.next_batch(device)
                with autocast_ctx(backend, amp_dtype):
                    _, loss, cos_sim = model(x, y)
                    loss_scaled = loss / grad_accum
                if use_scaler:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()
                accum_loss_t = accum_loss_t + loss.detach().float() / grad_accum
                accum_cos_t = accum_cos_t + cos_sim.detach().float() / grad_accum
                if grad_accum > 1 and micro_i < grad_accum - 1:
                    mark_step(backend)

            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            mark_step(backend)

            accum_loss = accum_loss_t.item()
            accum_cos = accum_cos_t.item()
            assert not math.isnan(accum_loss), f"NaN loss at step {step} in {stat_name}"
            pbar.set_postfix(loss=f"{accum_loss:.3f}", cos=f"{accum_cos:.3f}")

            if (step + 1) % eval_every == 0 or (step + 1) == steps:
                metrics = evaluate_jepa(model, W_head, unigram_logp, val_data, seq_len, device, backend, amp_dtype)
                elapsed = time.time() - t0
                tqdm.write(
                    f"  step {step+1:6d}/{steps} | loss={accum_loss:.4f} | "
                    f"R2={metrics['r2']:.4f} | cos={metrics['cos_sim']:.4f} | "
                    f"R@1={metrics['recall_1']*100:.2f}% | R@10={metrics['recall_10']*100:.2f}% | "
                    f"zero_ppl={metrics['zero_param_readout_ppl']:.1f} | time={elapsed:.1f}s"
                )
                history.append({"step": step + 1, "train_loss": accum_loss, "elapsed_s": elapsed, **metrics})

            if save_final and save_every > 0 and (step + 1) % save_every == 0:
                os.makedirs(ckpt_dir, exist_ok=True)
                step_ckpt = os.path.join(ckpt_dir, f"{stat_name}_step_{step+1:06d}.pt")
                trainable_state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
                torch.save(
                    {
                        "step": step + 1,
                        "stat_name": stat_name,
                        "alpha": alpha,
                        "history": history,
                        "model_state": trainable_state,
                    },
                    step_ckpt,
                )
                tqdm.write(f"  [ckpt] saved {step_ckpt}")
    finally:
        batcher.close()

    adapter_ppl = fit_linear_adapter_readout(
        model, W_head, unigram_logp, train_shards, tokenizer_path, val_data, seq_len, device, backend, amp_dtype,
        local_bin=local_bin,
    )
    peak_vram = get_peak_mem_gb(backend, device)
    total_time = time.time() - t0
    tqdm.write(f"  [Linear Adapter Readout] Val PPL = {adapter_ppl:.2f} | peak_mem={peak_vram:.2f}GB")

    final_metrics = history[-1]
    if save_final:
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f"{run_name}_final.pt")
        trainable_state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
        torch.save(
            {
                "step": steps,
                "run_name": run_name,
                "stat_name": stat_name,
                "alpha": alpha,
                "row_norm": row_norm,
                "final_metrics": final_metrics,
                "linear_adapter_readout_ppl": adapter_ppl,
                "history": history,
                "model_state": trainable_state,
            },
            ckpt_path,
        )
        print(f"  [final ckpt] saved {ckpt_path}")

    del model, optimizer, scaler
    empty_cache(backend)

    return {
        "run_name": run_name,
        "stat_name": stat_name,
        "alpha": alpha,
        "row_norm": row_norm,
        "final_r2": final_metrics["r2"],
        "final_cos_sim": final_metrics["cos_sim"],
        "recall_1": final_metrics["recall_1"],
        "recall_5": final_metrics["recall_5"],
        "recall_10": final_metrics["recall_10"],
        "zero_param_readout_ppl": final_metrics["zero_param_readout_ppl"],
        "linear_adapter_readout_ppl": adapter_ppl,
        "peak_vram_gb": peak_vram,
        "total_time_s": total_time,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer.json")
    parser.add_argument("--val_bin", type=str, default="artifacts/data/val.bin")
    parser.add_argument("--out_json", type=str, default="artifacts/results/jepa_results.json")
    parser.add_argument("--ckpt_dir", type=str, default="artifacts/checkpoints/jepa")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--micro_batch", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", *STAT_METHOD_NAMES],
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="Singular value power S^alpha")
    parser.add_argument("--row_norm", type=str, default="none", choices=ROW_NORM_MODES)
    parser.add_argument("--local_bin", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device, backend, amp_dtype = get_device_info()
    if args.micro_batch is None:
        args.micro_batch = 64 if backend == "tpu" else 8
    if args.grad_accum is None:
        args.grad_accum = 1 if backend == "tpu" else 4
    print(
        f"Device={device}, backend={backend}, dtype={amp_dtype}, "
        f"micro_batch={args.micro_batch}, grad_accum={args.grad_accum}, seq_len={args.seq_len}, steps={args.steps}"
    )

    train_shards = [] if args.local_bin else get_multi_style_shards()[1]
    val_data = np.memmap(args.val_bin, dtype=np.uint16, mode="r")

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    if os.path.exists(args.out_json):
        with open(args.out_json, "r") as f:
            results = json.load(f)
    else:
        results = {}

    methods = STAT_METHOD_NAMES if args.mode == "all" else [args.mode]
    for name in methods:
        sv_tag = make_run_name(name, "both", True, args.alpha, args.row_norm)
        run_key = name if sv_tag == f"{name}_frz" else sv_tag.replace("_frz", "", 1)
        results[run_key] = run_jepa(
            run_key, name, args.alpha, args.row_norm,
            train_shards, args.tokenizer, val_data, args.steps, args.eval_every,
            args.micro_batch, args.seq_len, args.grad_accum, args.lr,
            device, backend, amp_dtype, save_final=True, save_every=args.save_every, ckpt_dir=args.ckpt_dir, local_bin=args.local_bin, seed=args.seed,
        )
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved all JEPA results to {args.out_json}")


if __name__ == "__main__":
    main()
