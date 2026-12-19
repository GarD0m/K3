import argparse
import json
import math
import os
import time
import numpy as np
import torch
from tokenizers import Tokenizer
from tqdm import tqdm
from device_utils import autocast_ctx, empty_cache, get_device_info, get_peak_mem_gb, mark_step, reset_peak_mem, set_seed
from methods import (
    CORE_RUNS,
    FREEZE_MODES,
    INIT_MODES,
    ROW_NORM_MODES,
    make_run_name,
)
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


def compute_tied_scale(W: torch.Tensor, coeff: float = 2.0) -> float:
    """Closed-form scale: coeff * sqrt(V) / ||W||_F = coeff / (sqrt(d_io) * RMS(W))."""
    vocab_size = W.shape[0]
    frob_norm = float(W.float().norm().item())
    return coeff * math.sqrt(vocab_size) / (frob_norm + 1e-8)


def prepare_init_weights(
    init: str,
    alpha: float,
    row_norm: str,
    freeze_head: bool,
    tied: bool,
    learn_logit_scale: bool = False,
    logit_scale: float | None = None,
):
    """Load statistical weights; keep RMS=1.0 + ls_init=scale when learn_logit_scale, else fold scale into E/W."""
    if init == "random":
        return None, None, None, (float(logit_scale) if logit_scale is not None else 1.0)

    E, W_head, unigram_logp = load_stat_matrices(
        init,
        alpha=alpha,
        normalize="rms",
        row_norm=row_norm,
    )
    scale_E = float(logit_scale) if logit_scale is not None else compute_tied_scale(E)
    scale_W = float(logit_scale) if logit_scale is not None else compute_tied_scale(W_head)
    if learn_logit_scale:
        init_E = E
        init_W = None if tied else W_head
        ls_init = scale_E if tied else scale_W
    else:
        init_E = E * scale_E
        init_W = None if tied else (W_head * scale_W)
        ls_init = 1.0
    head_bias = unigram_logp if freeze_head else None
    return init_E, init_W, head_bias, ls_init


def run_experiment(
    run_name: str,
    init: str,
    freeze: str,
    tied: bool,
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
    ckpt_dir: str = "artifacts/checkpoints/llm",
    local_bin: str | None = None,
    seed: int = 42,
    logit_scale: float | None = None,
):
    freeze_emb = freeze in ("both", "both_ls", "emb")
    freeze_head = freeze in ("both", "both_ls", "head", "head_ls")
    learn_logit_scale = freeze in ("both_ls", "head_ls")
    if freeze in ("emb", "head", "head_ls"):
        tied = False

    print(
        f"\n=== Running LLM: {run_name} "
        f"(init={init}, freeze={freeze}, tied={tied}, alpha={alpha:g}, row_norm={row_norm}, seed={seed}) ==="
    )
    empty_cache(backend)
    reset_peak_mem(backend)
    set_seed(seed)

    init_E, init_W, head_bias, ls_init = prepare_init_weights(
        init=init,
        alpha=alpha,
        row_norm=row_norm,
        freeze_head=freeze_head,
        tied=tied,
        learn_logit_scale=learn_logit_scale,
        logit_scale=logit_scale,
    )

    if init_E is not None:
        vocab_size = init_E.shape[0]
    else:
        vocab_size = Tokenizer.from_file(tokenizer_path).get_vocab_size()

    model = LLMModel(
        vocab_size=vocab_size,
        d_io=1024,
        d_inner=512,
        n_layers=8,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1280,
        max_seq_len=seq_len,
        init_E=init_E,
        init_W_head=init_W,
        unigram_logp=head_bias,
        freeze_emb=freeze_emb,
        freeze_head=freeze_head,
        tied=tied,
        learn_logit_scale=learn_logit_scale,
        logit_scale_init=ls_init,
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
        batcher = LocalMemmapBatcher(local_bin, micro_batch, seq_len, seed=seed)
    else:
        batcher = StreamingTokenBatcher(train_shards, tokenizer_path, micro_batch, seq_len, seed=seed)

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
                cur_ls = float(model.logit_scale.item()) if model.logit_scale is not None else None
                ls_str = f" | ls={cur_ls:.4f}" if cur_ls is not None else ""
                tqdm.write(
                    f"  step {step+1:6d}/{steps} | train_loss={accum_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | val_ppl={val_ppl:7.2f}{ls_str} | "
                    f"mem={vram_gb:.2f}GB | time={elapsed:.1f}s"
                )
                entry = {
                    "step": step + 1,
                    "train_loss": accum_loss,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "elapsed_s": elapsed,
                }
                if cur_ls is not None:
                    entry["logit_scale"] = cur_ls
                history.append(entry)

            if save_final and save_every > 0 and (step + 1) % save_every == 0:
                os.makedirs(ckpt_dir, exist_ok=True)
                step_ckpt = os.path.join(ckpt_dir, f"{run_name}_step_{step+1:06d}.pt")
                trainable_state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
                torch.save(
                    {
                        "step": step + 1,
                        "run_name": run_name,
                        "init": init,
                        "freeze": freeze,
                        "tied": tied,
                        "alpha": alpha,
                        "row_norm": row_norm,
                        "history": history,
                        "model_state": trainable_state,
                    },
                    step_ckpt,
                )
                tqdm.write(f"  [ckpt] saved {step_ckpt}")
    finally:
        batcher.close()

    peak_vram = get_peak_mem_gb(backend, device)
    total_time = time.time() - t0
    final_ppl = history[-1]["val_ppl"]

    final_ls = float(model.logit_scale.item()) if model.logit_scale is not None else None

    if save_final:
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f"{run_name}_final.pt")
        trainable_state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
        torch.save(
            {
                "step": steps,
                "run_name": run_name,
                "init": init,
                "freeze": freeze,
                "tied": tied,
                "alpha": alpha,
                "row_norm": row_norm,
                "seed": seed,
                "logit_scale_init": ls_init if learn_logit_scale else None,
                "final_logit_scale": final_ls,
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
        "init": init,
        "freeze": freeze,
        "tied": tied,
        "alpha": alpha,
        "row_norm": row_norm,
        "seed": seed,
        "logit_scale_init": ls_init if learn_logit_scale else None,
        "final_logit_scale": final_ls,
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
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--micro_batch", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--init", type=str, default="random", choices=INIT_MODES)
    parser.add_argument("--freeze", type=str, default="none", choices=FREEZE_MODES)
    parser.add_argument("--untied", action="store_true", help="Untie emb and head weights")
    parser.add_argument("--alpha", type=float, default=0.5, help="Singular value power S^alpha")
    parser.add_argument("--row_norm", type=str, default="none", choices=ROW_NORM_MODES)
    parser.add_argument("--logit_scale", type=float, default=None, help="Override auto scale (default: 2*sqrt(V)/||E||_F ~ 0.0625)")
    parser.add_argument("--run_name", type=str, default=None, help="Override auto-generated run name")
    parser.add_argument("--run_all", action="store_true", help="Run all core comparison configs")
    parser.add_argument("--local_bin", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    device, backend, amp_dtype = get_device_info()
    if args.micro_batch is None:
        args.micro_batch = 32 if backend == "tpu" else 8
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
        for name, init_m, frz_m in [
            ("smoke_e2e", "random", "none"),
            ("smoke_bi_multi_frz", "bi_multi", "both"),
        ]:
            res = run_experiment(
                name, init_m, frz_m, True, 0.5, "none",
                train_shards, args.tokenizer, val_data,
                steps=20, eval_every=20, micro_batch=args.micro_batch,
                seq_len=args.seq_len, grad_accum=args.grad_accum, lr=args.lr,
                device=device, backend=backend, amp_dtype=amp_dtype, save_final=False, save_every=0,
                local_bin=args.local_bin, seed=args.seed,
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

    if args.run_all:
        for cfg in CORE_RUNS:
            tied = bool(cfg["tied"])
            rname = make_run_name(str(cfg["init"]), str(cfg["freeze"]), tied, float(cfg["alpha"]), str(cfg["row_norm"]))
            results[rname] = run_experiment(
                rname, str(cfg["init"]), str(cfg["freeze"]), tied, float(cfg["alpha"]), str(cfg["row_norm"]),
                train_shards, args.tokenizer, val_data,
                args.steps, args.eval_every, args.micro_batch, args.seq_len, args.grad_accum, args.lr,
                device, backend, amp_dtype, save_final=True, save_every=args.save_every, ckpt_dir=args.ckpt_dir, local_bin=args.local_bin, seed=args.seed,
            )
            with open(args.out_json, "w") as f:
                json.dump(results, f, indent=2)
    else:
        tied = (not args.untied) and (args.freeze not in ("emb", "head", "head_ls"))
        rname = args.run_name or make_run_name(
            args.init, args.freeze, tied, args.alpha, args.row_norm, args.logit_scale
        )
        results[rname] = run_experiment(
            rname, args.init, args.freeze, tied, args.alpha, args.row_norm,
            train_shards, args.tokenizer, val_data,
            args.steps, args.eval_every, args.micro_batch, args.seq_len, args.grad_accum, args.lr,
            device, backend, amp_dtype, save_final=True, save_every=args.save_every, ckpt_dir=args.ckpt_dir, local_bin=args.local_bin, seed=args.seed,
            logit_scale=args.logit_scale,
        )
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved all LLM results to {args.out_json}")


if __name__ == "__main__":
    main()
