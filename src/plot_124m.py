import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "private_lab" / "runs" / "metrics_124m.jsonl"
OUT_PATH = ROOT / "results" / "loss_curve_124m.png"


def main():
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Missing {METRICS_PATH}")

    rows = [json.loads(line) for line in METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("metrics_124m.jsonl is empty.")

    steps = [r["step"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    val_en = [r["val_en"] for r in rows]
    val_fr = [r["val_fr"] for r in rows]
    val_py = [r["val_py"] for r in rows]

    steady = [r["tok_per_sec"] for r in rows if r["step"] > 1] or [r["tok_per_sec"] for r in rows]
    avg_tps = sum(steady) / len(steady)
    best = min(rows, key=lambda r: r["val_loss"])

    print(f"Best step : {best['step']}")
    print(f"Val loss  : {best['val_loss']:.3f} (ppl={math.exp(best['val_loss']):.2f})")
    print(f"  EN      : {best['val_en']:.3f} (ppl={math.exp(best['val_en']):.2f})")
    print(f"  FR      : {best['val_fr']:.3f} (ppl={math.exp(best['val_fr']):.2f})")
    print(f"  PY      : {best['val_py']:.3f} (ppl={math.exp(best['val_py']):.2f})")
    print(f"Avg speed : {avg_tps:,.0f} tok/s (steady, excluding step 1 warmup)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(steps, train_loss, marker="o", markersize=3, linewidth=1.6, label="Train loss")
    ax1.plot(steps, val_loss, marker="s", markersize=3, linewidth=1.6, label="Val loss (weighted)")
    ax1.axvline(best["step"], color="gray", linestyle="--", linewidth=1, label=f"Best val ({best['val_loss']:.3f} @ {best['step']})")
    ax1.set_title(f"Givre-1-124M — Overall Loss ({avg_tps:,.0f} tok/s)")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(steps, val_en, marker="o", markersize=3, linewidth=1.6, label="EN (FineWeb-Edu)")
    ax2.plot(steps, val_fr, marker="s", markersize=3, linewidth=1.6, label="FR (FineWeb-2)")
    ax2.plot(steps, val_py, marker="^", markersize=3, linewidth=1.6, label="Python (codeparrot-clean)")
    ax2.set_title("Validation Loss by Domain")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Cross-entropy loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()