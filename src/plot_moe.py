import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "private_lab" / "runs" / "metrics_moe_e4k2.jsonl"
LOSS_OUT = ROOT / "results" / "loss_curve_moe_e4k2.png"
ROUTE_OUT = ROOT / "results" / "moe_routing_e4k2.png"

DOMAINS = [("en", "EN (FineWeb-Edu)"), ("fr", "FR (FineWeb-2)"), ("py", "Python (codeparrot-clean)")]


def max_domain_gap(routing_pct):
    mats = np.stack([np.asarray(routing_pct[d], dtype=np.float64) for d, _ in DOMAINS], axis=0)  # (3, L, E)
    gap = mats.max(axis=0) - mats.min(axis=0)  # (L, E)
    pairs = []
    for layer in range(gap.shape[0]):
        for expert in range(gap.shape[1]):
            vals = {d: float(mats[i, layer, expert]) for i, (d, _) in enumerate(DOMAINS)}
            pairs.append((float(gap[layer, expert]), layer, expert, vals))
    pairs.sort(reverse=True)
    return pairs


def main():
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Missing {METRICS_PATH}")

    rows = [json.loads(line) for line in METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("metrics_moe_e4k2.jsonl is empty.")

    init_row = rows[0]
    best = min(rows, key=lambda r: r["val_loss"])
    steady = [r["tok_per_sec"] for r in rows if r["step"] > 0 and r["tok_per_sec"] > 0]
    avg_tps = sum(steady) / len(steady) if steady else 0.0

    print(f"Init step : {init_row['step']} | val={init_row['val_loss']:.3f} (ppl={math.exp(init_row['val_loss']):.2f})")
    print(f"Best step : {best['step']} | val={best['val_loss']:.3f} (ppl={math.exp(best['val_loss']):.2f}) | aux={best['aux_loss']:.3f}")
    print(f"  Delta   : {best['val_loss'] - init_row['val_loss']:+.3f} vs dense 124M baseline")
    print(f"  EN      : {best['val_en']:.3f} (ppl={math.exp(best['val_en']):.2f}, {best['val_en'] - init_row['val_en']:+.3f})")
    print(f"  FR      : {best['val_fr']:.3f} (ppl={math.exp(best['val_fr']):.2f}, {best['val_fr'] - init_row['val_fr']:+.3f})")
    print(f"  PY      : {best['val_py']:.3f} (ppl={math.exp(best['val_py']):.2f}, {best['val_py'] - init_row['val_py']:+.3f})")
    print(f"Avg speed : {avg_tps:,.0f} tok/s (steady, excluding step 0)")

    init_gaps = max_domain_gap(init_row["routing_pct"])
    best_gaps = max_domain_gap(best["routing_pct"])
    print(f"\nMax per-(layer, expert) EN/FR/PY spread: step 0 = {init_gaps[0][0]:.2f}% -> step {best['step']} = {best_gaps[0][0]:.2f}%")
    print(f"Top 5 most domain-skewed slots at step {best['step']}:")
    for g, layer, exp, vals in best_gaps[:5]:
        print(f"  L{layer:02d} E{exp}: gap={g:5.2f}%  (en={vals['en']:.1f}%, fr={vals['fr']:.1f}%, py={vals['py']:.1f}%)")

    # 1. Loss curves comparing MoE vs step-0 dense baseline
    steps = [r["step"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    train_pts = [(r["step"], r["train_loss"]) for r in rows if r["train_loss"] is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    if train_pts:
        ax1.plot([p[0] for p in train_pts], [p[1] for p in train_pts], marker="o", markersize=3, linewidth=1.4, alpha=0.8, label="Train CE (MoE)")
    ax1.plot(steps, val_loss, marker="s", markersize=3.5, linewidth=1.8, label="Val CE (MoE weighted)")
    ax1.axhline(init_row["val_loss"], color="gray", linestyle="--", linewidth=1.2, label=f"Dense 124M baseline ({init_row['val_loss']:.3f})")
    ax1.set_title(f"Givre-1-MoE (E=4, K=2) — Overall Loss ({avg_tps:,.0f} tok/s)")
    ax1.set_xlabel("Step (after upcycling)")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    colors = {"en": "#1f77b4", "fr": "#ff7f0e", "py": "#2ca02c"}
    for key, label in DOMAINS:
        vals = [r[f"val_{key}"] for r in rows]
        ax2.plot(steps, vals, marker="o", markersize=3, linewidth=1.6, color=colors[key], label=label)
        ax2.axhline(init_row[f"val_{key}"], color=colors[key], linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.set_title("Validation Loss by Domain (dotted = dense 124M)")
    ax2.set_xlabel("Step (after upcycling)")
    ax2.set_ylabel("Cross-entropy loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    LOSS_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(LOSS_OUT, dpi=150)
    plt.close(fig)
    print(f"\nSaved -> {LOSS_OUT}")

    # 2. Per-layer expert routing heatmap at best step
    mats = [np.asarray(best["routing_pct"][d], dtype=np.float64) for d, _ in DOMAINS]
    n_layers, n_experts = mats[0].shape
    ideal = 100.0 / n_experts
    max_dev = max(abs(m - ideal).max() for m in mats)
    span = max(5.0, float(max_dev))

    fig, axes = plt.subplots(1, 3, figsize=(13, 6.2), sharey=True, layout="constrained")
    im = None
    for ax, mat, (_, title) in zip(axes, mats, DOMAINS):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=ideal - span, vmax=ideal + span, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(n_experts))
        ax.set_xticklabels([f"E{e}" for e in range(n_experts)])
        ax.set_xlabel("Expert")
        for r in range(n_layers):
            for c in range(n_experts):
                ax.text(c, r, f"{mat[r, c]:.1f}", ha="center", va="center", fontsize=7.5, color="black")

    axes[0].set_yticks(range(n_layers))
    axes[0].set_yticklabels([f"L{i:02d}" for i in range(n_layers)])
    axes[0].set_ylabel("Transformer Layer")

    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label(f"% of tokens routed (balanced = {ideal:.0f}%)")
    fig.suptitle(f"Givre-1-MoE (E=4, K=2) Routing by Layer & Domain — Step {best['step']}", fontsize=12)
    fig.savefig(ROUTE_OUT, dpi=150)
    plt.close(fig)
    print(f"Saved -> {ROUTE_OUT}")


if __name__ == "__main__":
    main()