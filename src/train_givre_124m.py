import argparse
import contextlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from train_givre import CONFIGS, GivreLLM, get_lr

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"
DATA_DIR = LAB / "data_124m"
CKPT_DIR = LAB / "checkpoints"
RUN_DIR = LAB / "runs"

DOMAINS = ("en", "fr", "py")
MIX = {"en": 0.45, "fr": 0.35, "py": 0.20}


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load_memmaps(data_dir):
    train_mms, val_mms = {}, {}
    for d in DOMAINS:
        train_mms[d] = np.memmap(data_dir / f"train_{d}.bin", dtype=np.uint16, mode="r")
        val_mms[d] = np.memmap(data_dir / f"val_{d}.bin", dtype=np.uint16, mode="r")
    return train_mms, val_mms


def get_mixed_batch(mms, bs, block_size, mix, device):
    weights = [mix[d] for d in DOMAINS]
    chosen = random.choices(DOMAINS, weights=weights, k=bs)
    xs, ys = [], []
    for d in chosen:
        mm = mms[d]
        i = random.randint(0, len(mm) - block_size - 2)
        chunk = np.asarray(mm[i : i + block_size + 1], dtype=np.int64)
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    x = torch.from_numpy(np.stack(xs)).to(device)
    y = torch.from_numpy(np.stack(ys)).to(device)
    return x, y


@torch.no_grad()
def estimate_domain_losses(model, val_mms, bs, block_size, device, use_bf16, iters=15):
    model.eval()
    rng = random.Random(1337)  # Fixed seed = apples-to-apples val curves
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    results = {}

    for d in DOMAINS:
        mm = val_mms[d]
        losses = []
        for _ in range(iters):
            xs, ys = [], []
            for _ in range(bs):
                i = rng.randint(0, len(mm) - block_size - 2)
                chunk = np.asarray(mm[i : i + block_size + 1], dtype=np.int64)
                xs.append(chunk[:-1])
                ys.append(chunk[1:])
            x = torch.from_numpy(np.stack(xs)).to(device)
            y = torch.from_numpy(np.stack(ys)).to(device)
            with amp:
                _, loss = model(x, y)
            losses.append(loss.item())
        results[d] = sum(losses) / len(losses)

    model.train()
    weighted = sum(MIX[d] * results[d] for d in DOMAINS)
    return weighted, results


def main():
    parser = argparse.ArgumentParser(description="Train Givre-1-124M on EN/FR/Python memmap shards")
    parser.add_argument("--bench", action="store_true", help="Run 50-step speed/VRAM benchmark (no files saved)")
    parser.add_argument("--bench-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    args = parser.parse_args()

    cfg = dict(CONFIGS["124m"])
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.eval_every is not None:
        cfg["eval_every"] = args.eval_every
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        cfg["grad_accum"] = args.grad_accum

    meta_path = DATA_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run src\\prepare_data_124m.py first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["vocab_size"] == cfg["vocab_size"], "Tokenizer vocab mismatch!"
    tok_name = meta["tokenizer"]
    tok_path = LAB / tok_name
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing tokenizer: {tok_path}")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "givre_124m.pt"
    best_ckpt_path = CKPT_DIR / "givre_124m_best.pt"
    metrics_path = RUN_DIR / "metrics_124m.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda" and torch.cuda.is_bf16_supported())
    tok_per_step = cfg["batch_size"] * cfg["grad_accum"] * cfg["block_size"]
    print(f"Givre-1-124M | Device: {device} | bf16: {use_bf16} | Tokenizer: {tok_name}")
    print(f"bs={cfg['batch_size']} x grad_accum={cfg['grad_accum']} x seq={cfg['block_size']} = {tok_per_step:,} tok/step")
    print(f"Mix: EN {MIX['en']:.0%} / FR {MIX['fr']:.0%} / PY {MIX['py']:.0%} | Max steps: {cfg['max_steps']:,}")

    train_mms, val_mms = load_memmaps(DATA_DIR)
    for d in DOMAINS:
        print(f"  [{d}] train={len(train_mms[d]):,} tok | val={len(val_mms[d]):,} tok")

    model = GivreLLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.1, betas=(0.9, 0.95))
    start_step = 0
    best_val = float("inf")

    if not args.bench and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt.get("best_val", float("inf"))
        print(f"Resumed from step {start_step} (best_val={best_val:.3f})")

    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    # Optional benchmark mode (no checkpoints or metrics saved)
    if args.bench:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        warmup = 5
        total = max(warmup + 5, args.bench_steps)
        t_bench = None
        bench_tokens = 0
        print(f"\nRunning {total}-step benchmark (first {warmup} steps = ROCm warmup)...")

        for step in range(total):
            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(cfg["grad_accum"]):
                x, y = get_mixed_batch(train_mms, cfg["batch_size"], cfg["block_size"], MIX, device)
                with amp:
                    _, loss = model(x, y)
                    loss = loss / cfg["grad_accum"]
                loss.backward()
                loss_accum += loss.item()
                if step >= warmup:
                    bench_tokens += x.numel()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step == warmup - 1:
                if device == "cuda":
                    torch.cuda.synchronize()
                t_bench = time.time()
            if step in (0, warmup, total - 1):
                print(f"  bench step {step + 1:3d}/{total} | loss={loss_accum:.3f}")

        if device == "cuda":
            torch.cuda.synchronize()
        dt = max(time.time() - t_bench, 1e-6)
        tps = bench_tokens / dt
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0
        est_hours = (cfg["max_steps"] * tok_per_step) / max(tps, 1.0) / 3600.0
        print(f"\n--- Benchmark Result ---")
        print(f"Steady speed : {tps:,.0f} tok/s")
        print(f"Peak VRAM    : {peak_gb:.2f} GB")
        print(f"Est. 20k run : ~{est_hours:.2f} hours ({cfg['max_steps'] * tok_per_step / 1e6:.0f}M tokens)")
        return

    # Full resumable training loop (Ctrl+C saves safely)
    t0 = time.time()
    tokens_seen = 0
    completed_steps = start_step

    try:
        for step in range(start_step, cfg["max_steps"]):
            lr = get_lr(step, cfg["max_steps"], cfg["lr"])
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(cfg["grad_accum"]):
                x, y = get_mixed_batch(train_mms, cfg["batch_size"], cfg["block_size"], MIX, device)
                with amp:
                    _, loss = model(x, y)
                    loss = loss / cfg["grad_accum"]
                loss.backward()
                loss_accum += loss.item()
                tokens_seen += x.numel()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            completed_steps = step + 1

            if completed_steps % cfg["eval_every"] == 0 or step == 0 or completed_steps == cfg["max_steps"]:
                dt = max(time.time() - t0, 1e-6)
                tps = tokens_seen / dt
                val_loss, dom_vals = estimate_domain_losses(
                    model, val_mms, cfg["batch_size"], cfg["block_size"], device, use_bf16, iters=15
                )

                is_best = val_loss < best_val
                if is_best:
                    best_val = val_loss
                    atomic_save({
                        "model": model.state_dict(),
                        "step": completed_steps,
                        "val_loss": val_loss,
                        "val_domains": dom_vals,
                        "mode": "124m",
                        "cfg": cfg,
                        "tokenizer": tok_name,
                        "mix": MIX,
                    }, best_ckpt_path)

                marker = " *BEST*" if is_best else ""
                print(
                    f"step {completed_steps:5d}/{cfg['max_steps']} | train={loss_accum:.3f} | "
                    f"val={val_loss:.3f} (en={dom_vals['en']:.3f}, fr={dom_vals['fr']:.3f}, py={dom_vals['py']:.3f}) | "
                    f"lr={lr:.2e} | {tps:,.0f} tok/s{marker}"
                )

                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "step": completed_steps,
                        "train_loss": round(loss_accum, 4),
                        "val_loss": round(val_loss, 4),
                        "val_en": round(dom_vals["en"], 4),
                        "val_fr": round(dom_vals["fr"], 4),
                        "val_py": round(dom_vals["py"], 4),
                        "lr": lr,
                        "tok_per_sec": round(tps, 1),
                    }) + "\n")

                atomic_save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": completed_steps,
                    "best_val": best_val,
                    "mode": "124m",
                    "cfg": cfg,
                    "tokenizer": tok_name,
                    "mix": MIX,
                }, ckpt_path)
                t0, tokens_seen = time.time(), 0

    except KeyboardInterrupt:
        if completed_steps > start_step:
            print(f"\nInterrupted! Saving checkpoint at step {completed_steps}...")
            atomic_save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": completed_steps,
                "best_val": best_val,
                "mode": "124m",
                "cfg": cfg,
                "tokenizer": tok_name,
                "mix": MIX,
            }, ckpt_path)
            print("Saved safely. Re-run the script anytime to resume.")


if __name__ == "__main__":
    main()