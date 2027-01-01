import argparse
import contextlib
import json
import time
from pathlib import Path

import torch

from train_givre import CONFIGS, GivreLLM, get_lr
from train_givre_124m import (
    DOMAINS,
    MIX,
    atomic_save,
    estimate_domain_losses,
    get_mixed_batch,
    load_memmaps,
)

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"
DATA_DIR = LAB / "data_124m"
CKPT_DIR = LAB / "checkpoints"
RUN_DIR = LAB / "runs"


def main():
    parser = argparse.ArgumentParser(
        description="Matched dense 124M continuation control for Givre-1-MoE ablation"
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Matches MoE peak LR")
    parser.add_argument("--max-steps", type=int, default=5000, help="Matches MoE step budget")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--base-ckpt", type=str, default=str(CKPT_DIR / "givre_124m_best.pt"))
    args = parser.parse_args()

    cfg = dict(CONFIGS["124m"])
    cfg["max_steps"] = args.max_steps
    cfg["eval_every"] = args.eval_every
    cfg["batch_size"] = args.batch_size
    cfg["grad_accum"] = args.grad_accum

    base_path = Path(args.base_ckpt)
    if not base_path.exists():
        raise FileNotFoundError(f"Missing base checkpoint: {base_path}")

    meta_path = DATA_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run src\\prepare_data_124m.py first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tok_name = meta["tokenizer"]

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "givre_124m_ctrl.pt"
    best_ckpt_path = CKPT_DIR / "givre_124m_ctrl_best.pt"
    metrics_path = RUN_DIR / "metrics_124m_ctrl.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda" and torch.cuda.is_bf16_supported())
    tok_per_step = cfg["batch_size"] * cfg["grad_accum"] * cfg["block_size"]

    print(f"Givre-1-124M Dense Control | Device: {device} | bf16: {use_bf16}")
    print(f"bs={cfg['batch_size']} x grad_accum={cfg['grad_accum']} x seq={cfg['block_size']} = {tok_per_step:,} tok/step")
    print(f"lr={args.lr:.1e} (fresh AdamW) | max_steps={args.max_steps:,} | Tokenizer: {tok_name}")

    train_mms, val_mms = load_memmaps(DATA_DIR)
    model = GivreLLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.2f}M (dense)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    start_step = 0
    best_val = float("inf")
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt.get("best_val", float("inf"))
        print(f"Resumed {ckpt_path.name} from step {start_step} (best_val={best_val:.3f})")
    else:
        base_ckpt = torch.load(base_path, map_location="cpu", weights_only=True)
        model.load_state_dict(base_ckpt["model"])
        b_step = base_ckpt.get("step", "?")
        b_val = base_ckpt.get("val_loss")
        b_val_str = f"{b_val:.3f}" if isinstance(b_val, (int, float)) else str(b_val)
        print(f"Loaded starting weights from {base_path.name} (step {b_step}, val={b_val_str}) with fresh AdamW")
        del base_ckpt

    # Log step-0 baseline for exact apples-to-apples curve alignment with MoE
    if start_step == 0:
        val_loss, dom_vals = estimate_domain_losses(
            model, val_mms, args.eval_batch_size, cfg["block_size"], device, use_bf16, iters=15
        )
        best_val = val_loss
        print(
            f"step     0/{args.max_steps} | val={val_loss:.3f} "
            f"(en={dom_vals['en']:.3f}, fr={dom_vals['fr']:.3f}, py={dom_vals['py']:.3f}) *INIT*"
        )
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "step": 0,
                "train_loss": None,
                "val_loss": round(val_loss, 4),
                "val_en": round(dom_vals["en"], 4),
                "val_fr": round(dom_vals["fr"], 4),
                "val_py": round(dom_vals["py"], 4),
                "lr": 0.0,
                "tok_per_sec": 0.0,
            }) + "\n")

    t0 = time.time()
    tokens_seen = 0
    completed_steps = start_step

    try:
        for step in range(start_step, args.max_steps):
            lr = get_lr(step, args.max_steps, args.lr)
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

            if completed_steps % args.eval_every == 0 or completed_steps == args.max_steps:
                dt = max(time.time() - t0, 1e-6)
                tps = tokens_seen / dt
                val_loss, dom_vals = estimate_domain_losses(
                    model, val_mms, args.eval_batch_size, cfg["block_size"], device, use_bf16, iters=15
                )

                is_best = val_loss < best_val
                if is_best:
                    best_val = val_loss
                    atomic_save({
                        "model": model.state_dict(),
                        "step": completed_steps,
                        "val_loss": val_loss,
                        "val_domains": dom_vals,
                        "mode": "124m_ctrl",
                        "cfg": cfg,
                        "tokenizer": tok_name,
                        "mix": MIX,
                    }, best_ckpt_path)

                marker = " *BEST*" if is_best else ""
                print(
                    f"step {completed_steps:5d}/{args.max_steps} | train={loss_accum:.3f} | "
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
                    "mode": "124m_ctrl",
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
                "mode": "124m_ctrl",
                "cfg": cfg,
                "tokenizer": tok_name,
                "mix": MIX,
            }, ckpt_path)
            print("Saved safely. Re-run the exact same command to resume.")


if __name__ == "__main__":
    main()