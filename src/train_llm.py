import argparse
import json
import math
import os
import time
import numpy as np
import torch
from tqdm import tqdm
from device_utils import autocast_ctx, empty_cache, get_device_info, get_peak_mem_gb, mark_step, reset_peak_mem
from models import LLMModel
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


@torch.no_grad()
def evaluate_llm(
    model: LLMModel,
    val_data: np.ndarray,
    seq_len: int,
    device,
    backend: str,
    amp_dtype: torch.dtype,
    num_tokens: int = 200_000,
):
    model.eval()
    eval_bs = 16 if backend == "tpu" else 2
    n_seqs = max(eval_bs, (num_tokens // seq_len // eval_bs) * eval_bs)
    stride = (len(val_data) - seq_len - 1) // n_seqs
    total_loss = 0.0
    total_count = 0

    for start_idx in range(0, n_seqs, eval_bs):
        end_idx = start_idx + eval_bs
        xs = []
        ys = []
        for s in range(start_idx, end_idx):
            pos = s * stride
            xs.append(val_data[pos : pos + seq_len])
            ys.append(val_data[pos + 1 : pos + 1 + seq_len])
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        with autocast_ctx(backend, amp_dtype):
            _, loss = model(x, y)
        mark_step(backend)
        total_loss += loss.item() * x.numel()
        total_count += x.numel()

    model.train()
    mean_loss = total_loss / total_count
    return mean_loss, math.exp(mean_loss)


def lr_schedule(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    return max_lr


def run_experiment(
    run_name: str,
    stat_name: str | None,
    alpha: float,
    freeze_emb: bool,
    freeze_head: bool,
    tied: bool,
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
    ckpt_dir: str = "artifacts/checkpoints/llm",
    local_bin: str | None = None,
):
    print(f"\n=== Running LLM: {run_name} ===")
    empty_cache(backend)
    reset_peak_mem(backend)
    torch.manual_seed(42)

    init_E = None
    init_W = None
    unigram_logp = None
    if stat_name is not None:
        E, W_head, unigram_logp = load_stat_matrices(stat_name, alpha=alpha, normalize="rms")
        init_E = E if freeze_emb else None
        init_W = W_head if freeze_head else None
        if not freeze_head:
            unigram_logp = None

    model = LLMModel(
        vocab_size=8192,
        d_io=1024,
        d_inner=512,
        n_layers=6,
        n_heads=8,
        d_ff=1536,
        max_seq_len=seq_len,
        init_E=init_E,
        init_W_head=init_W,
        unigram_logp=unigram_logp,
        freeze_emb=freeze_emb,
        freeze_head=freeze_head,
        tied=tied,
    ).to(device=device, dtype=amp_dtype)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Params: trainable={n_trainable:,} / total={n_total:,} | dtype={amp_dtype}")

    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.05, fused=(backend == "cuda")
    )
    use_scaler = backend == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history = []
    t0 = time.time()
    warmup_steps = min(1000, max(1, steps // 50))
    if local_bin is not None:
        batcher = LocalMemmapBatcher(local_bin, micro_batch, seq_len, seed=42)
    else:
        batcher = StreamingTokenBatcher(train_shards, tokenizer_path, micro_batch, seq_len, seed=42)

    pbar = tqdm(range(steps), desc=run_name, dynamic_ncols=True)
    try:
        for step in pbar:
            cur_lr = lr_schedule(step, steps, warmup_steps, lr, lr * 0.2)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            for micro_i in range(grad_accum):
                x, y = batcher.next_batch(device)
                with autocast_ctx(backend, amp_dtype):
                    _, loss = model(x, y)
                    loss_scaled = loss / grad_accum
                if use_scaler:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()
                accum_loss_t = accum_loss_t + loss.detach().float() / grad_accum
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
            assert not math.isnan(accum_loss), f"NaN loss at step {step} in {run_name}"
            pbar.set_postfix(loss=f"{accum_loss:.3f}", lr=f"{cur_lr:.1e}")

            if (step + 1) % eval_every == 0 or (step + 1) == steps:
                val_loss, val_ppl = evaluate_llm(model, val_data, seq_len, device, backend, amp_dtype)
                elapsed = time.time() - t0
                vram_gb = get_peak_mem_gb(backend, device)
                tqdm.write(
                    f"  step {step+1:6d}/{steps} | train_loss={accum_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | val_ppl={val_ppl:7.2f} | "
                    f"mem={vram_gb:.2f}GB | time={elapsed:.1f}s"
                )
                history.append(
                    {
                        "step": step + 1,
                        "train_loss": accum_loss,
                        "val_loss": val_loss,
                        "val_ppl": val_ppl,
                        "elapsed_s": elapsed,
                    }
                )
    finally:
        batcher.close()

    peak_vram = get_peak_mem_gb(backend, device)
    total_time = time.time() - t0
    final_ppl = history[-1]["val_ppl"]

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
                "freeze_emb": freeze_emb,
                "freeze_head": freeze_head,
                "tied": tied,
                "final_val_ppl": final_ppl,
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
        "freeze_emb": freeze_emb,
        "freeze_head": freeze_head,
        "tied": tied,
        "n_trainable": n_trainable,
        "final_val_ppl": final_ppl,
        "final_val_loss": history[-1]["val_loss"],
        "peak_vram_gb": peak_vram,
        "total_time_s": total_time,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=str, default="artifacts/tokenizer.json")
    parser.add_argument("--val_bin", type=str, default="artifacts/data/val.bin")
    parser.add_argument("--out_json", type=str, default="artifacts/results/llm_results.json")
    parser.add_argument("--ckpt_dir", type=str, default="artifacts/checkpoints/llm")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--micro_batch", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=[
            "all",
            "e2e_tied",
            "e2e_untied",
            "random_ortho_both_frozen",
            "spmi_svd_both_frozen",
            "multi_horizon_svd_both_frozen",
            "hellinger_svd_both_frozen",
            "cca_svd_both_frozen",
            "ablation_enc_only",
            "ablation_head_only",
            "ablation_alpha0",
        ],
    )
    parser.add_argument("--stat_name", type=str, default="spmi_svd")
    parser.add_argument("--local_bin", type=str, default=None)
    parser.add_argument("--smoke_test", action="store_true")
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

    if args.smoke_test:
        mem_limit = 15.0 if backend == "tpu" else 3.8
        for name, stat, fe, fh, tied in [
            ("smoke_e2e_tied", None, False, False, True),
            ("smoke_e2e_untied", None, False, False, False),
            ("smoke_spmi_both_frozen", "spmi_svd", True, True, False),
        ]:
            res = run_experiment(
                name, stat, 0.5, fe, fh, tied, train_shards, args.tokenizer, val_data,
                steps=20, eval_every=20, micro_batch=args.micro_batch,
                seq_len=args.seq_len, grad_accum=args.grad_accum, lr=args.lr,
                device=device, backend=backend, amp_dtype=amp_dtype, save_final=False,
                local_bin=args.local_bin,
            )
            assert res["peak_vram_gb"] < mem_limit, f"Mem too high: {res['peak_vram_gb']}"
        print("\nSmoke test PASSED!")
        return

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    if os.path.exists(args.out_json):
        with open(args.out_json, "r") as f:
            results = json.load(f)
    else:
        results = {}

    core_configs = [
        ("e2e_tied", None, 0.5, False, False, True),
        ("e2e_untied", None, 0.5, False, False, False),
        ("random_ortho_both_frozen", "random_ortho", 0.5, True, True, False),
        ("spmi_svd_both_frozen", "spmi_svd", 0.5, True, True, False),
        ("multi_horizon_svd_both_frozen", "multi_horizon_svd", 0.5, True, True, False),
        ("hellinger_svd_both_frozen", "hellinger_svd", 0.5, True, True, False),
        ("cca_svd_both_frozen", "cca_svd", 0.5, True, True, False),
    ]
    core_map = {c[0]: c for c in core_configs}

    if args.mode == "all":
        for rname, sname, alpha, fe, fh, tied in core_configs:
            results[rname] = run_experiment(
                rname, sname, alpha, fe, fh, tied, train_shards, args.tokenizer, val_data,
                args.steps, args.eval_every, args.micro_batch, args.seq_len, args.grad_accum, args.lr,
                device, backend, amp_dtype, save_final=True, ckpt_dir=args.ckpt_dir, local_bin=args.local_bin,
            )
            with open(args.out_json, "w") as f:
                json.dump(results, f, indent=2)

        stat_runs = [
            "spmi_svd_both_frozen",
            "multi_horizon_svd_both_frozen",
            "hellinger_svd_both_frozen",
            "cca_svd_both_frozen",
        ]
        best_run = min(stat_runs, key=lambda k: results[k]["final_val_ppl"])
        best_stat = results[best_run]["stat_name"]
        print(f"\n>>> Best statistical method: {best_stat} (val_ppl={results[best_run]['final_val_ppl']:.2f}). Running ablations...")

        ablation_configs = [
            (f"{best_stat}_enc_only_frozen", best_stat, 0.5, True, False, False),
            (f"{best_stat}_head_only_frozen", best_stat, 0.5, False, True, False),
            (f"{best_stat}_both_frozen_alpha0", best_stat, 0.0, True, True, False),
        ]
        for rname, sname, alpha, fe, fh, tied in ablation_configs:
            results[rname] = run_experiment(
                rname, sname, alpha, fe, fh, tied, train_shards, args.tokenizer, val_data,
                args.steps, args.eval_every, args.micro_batch, args.seq_len, args.grad_accum, args.lr,
                device, backend, amp_dtype, save_final=True, ckpt_dir=args.ckpt_dir, local_bin=args.local_bin,
            )
            with open(args.out_json, "w") as f:
                json.dump(results, f, indent=2)
    else:
        if args.mode in core_map:
            cfg = core_map[args.mode]
        elif args.mode == "ablation_enc_only":
            cfg = (f"{args.stat_name}_enc_only_frozen", args.stat_name, 0.5, True, False, False)
        elif args.mode == "ablation_head_only":
            cfg = (f"{args.stat_name}_head_only_frozen", args.stat_name, 0.5, False, True, False)
        elif args.mode == "ablation_alpha0":
            cfg = (f"{args.stat_name}_both_frozen_alpha0", args.stat_name, 0.0, True, True, False)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")

        rname, sname, alpha, fe, fh, tied = cfg
        results[rname] = run_experiment(
            rname, sname, alpha, fe, fh, tied, train_shards, args.tokenizer, val_data,
            args.steps, args.eval_every, args.micro_batch, args.seq_len, args.grad_accum, args.lr,
            device, backend, amp_dtype, save_final=True, ckpt_dir=args.ckpt_dir, local_bin=args.local_bin,
        )
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved all LLM results to {args.out_json}")


if __name__ == "__main__":
    main()
