import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DOMAINS = [("en", "EN"), ("fr", "FR"), ("py", "Python")]


def main():
    parser = argparse.ArgumentParser(description="Plot Givre-1 SFT loss curves")
    parser.add_argument("--arch", type=str, default="moe_e4k2")
    parser.add_argument("--run-tag", type=str, default="", help="Optional suffix such as v2")
    args = parser.parse_args()

    suffix = f"_{args.run_tag}" if args.run_tag else ""
    metrics_path = ROOT / "private_lab" / "runs" / f"metrics_sft_{args.arch}{suffix}.jsonl"
    out_path = ROOT / "results" / f"loss_curve_sft_{args.arch}{suffix}.png"

    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing {metrics_path}")

    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{metrics_path.name} is empty.")

    init_row = rows[0]
    best = min(rows, key=lambda r: r["val_loss"])
    steady = [r["tok_per_sec"] for r in rows if r["step"] > 0 and r["tok_per_sec"] > 0]
    avg_tps = sum(steady) / len(steady) if steady else 0.0

    print(f"Init step : {init_row['step']} | val={init_row['val_loss']:.4f} (ppl={math.exp(init_row['val_loss']):.2f}) | aux={init_row.get('aux_loss')}")
    print(f"Best step : {best['step']} | val={best['val_loss']:.4f} (ppl={math.exp(best['val_loss']):.2f}) | aux={best.get('aux_loss')}")
    print(f"  Delta   : {best['val_loss'] - init_row['val_loss']:+.4f}")
    for key, label in DOMAINS:
        i_v = init_row["val_domains"].get(key)
        b_v = best["val_domains"].get(key)
        if i_v is not None and b_v is not None:
            print(f"  {label:<6}  : {i_v:.4f} -> {b_v:.4f} ({b_v - i_v:+.4f}, ppl={math.exp(b_v):.2f})")
    print(f"Avg speed : {avg_tps:,.0f} tok/s (steady, excluding step 0)")

    steps = [r["step"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    train_pts = [(r["step"], r["train_loss"]) for r in rows if r["train_loss"] is not None]
    tag_label = f" {args.run_tag}" if args.run_tag else ""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    if train_pts:
        ax1.plot([p[0] for p in train_pts], [p[1] for p in train_pts], marker="o", markersize=3, linewidth=1.4, alpha=0.8, label="Train CE (assistant tok)")
    ax1.plot(steps, val_loss, marker="s", markersize=3.5, linewidth=1.8, label="Val CE (assistant tok)")
    ax1.set_title(f"Givre-1-MoE SFT{tag_label} — Overall Loss ({avg_tps:,.0f} tok/s)")
    ax1.set_xlabel("Step (2 epochs)")
    ax1.set_ylabel("Cross-entropy loss (assistant tokens)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    colors = {"en": "#1f77b4", "fr": "#ff7f0e", "py": "#2ca02c"}
    for key, label in DOMAINS:
        pts = [(r["step"], r["val_domains"][key]) for r in rows if key in r["val_domains"]]
        if pts:
            ax2.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=3, linewidth=1.6, color=colors[key], label=label)
    ax2.set_title(f"SFT{tag_label} Validation Loss by Domain")
    ax2.set_xlabel("Step (2 epochs)")
    ax2.set_ylabel("Cross-entropy loss (assistant tokens)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()