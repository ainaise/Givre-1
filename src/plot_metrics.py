import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "private_lab" / "runs"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_mode(mode: str):
    path = RUN_DIR / f"metrics_{mode}.jsonl"
    if not path.exists():
        print(f"[{mode}] Aucun fichier trouve : {path}")
        return

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print(f"[{mode}] Fichier vide : {path}")
        return

    steps = [r["step"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    tps_steady = [r["tok_per_sec"] for r in rows if r["step"] > 1]
    avg_tps = sum(tps_steady) / len(tps_steady) if tps_steady else rows[0]["tok_per_sec"]

    best_idx = min(range(len(val_loss)), key=val_loss.__getitem__)
    best_step = steps[best_idx]
    best_val = val_loss[best_idx]
    best_ppl = math.exp(best_val)

    plt.figure(figsize=(8, 4.8))
    plt.plot(steps, train_loss, marker="o", linewidth=2, label="Train loss")
    plt.plot(steps, val_loss, marker="s", linewidth=2, label="Val loss")
    plt.axvline(best_step, color="gray", linestyle="--", linewidth=1, label=f"Meilleur val ({best_val:.3f} @ step {best_step})")
    plt.xlabel("Step")
    plt.ylabel("Loss (cross-entropy)")
    plt.title(f"Givre-1 ({mode}) — Courbe d'entrainement (moy. {avg_tps:,.0f} tok/s)")
    plt.grid(True, alpha=0.3)
    plt.legend()

    out_path = RESULTS_DIR / f"loss_curve_{mode}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"| {mode} | step {best_step} | val={best_val:.3f} | ppl={best_ppl:.2f} | {avg_tps:,.0f} tok/s | -> {out_path.name}")


if __name__ == "__main__":
    for m in ("tiny", "36m", "124m"):
        plot_mode(m)