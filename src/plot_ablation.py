import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CTRL_PATH = ROOT / "private_lab" / "runs" / "metrics_124m_ctrl.jsonl"
MOE_PATH = ROOT / "private_lab" / "runs" / "metrics_moe_e4k2.jsonl"
OUT_PATH = ROOT / "results" / "ablation_moe_vs_dense.png"


def load_by_step(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path.name} is empty.")
    by_step = {int(r["step"]): r for r in rows}
    return [by_step[s] for s in sorted(by_step)], by_step


def steady_avg_tps(rows):
    vals = [r["tok_per_sec"] for r in rows if r["step"] > 0 and r["tok_per_sec"] > 0]
    return sum(vals) / len(vals) if vals else 0.0


def main():
    ctrl_rows, ctrl_map = load_by_step(CTRL_PATH)
    moe_rows, moe_map = load_by_step(MOE_PATH)

    common_steps = sorted(set(ctrl_map) & set(moe_map))
    if not common_steps:
        raise ValueError("No overlapping steps between control and MoE logs.")

    ctrl_tps = steady_avg_tps(ctrl_rows)
    moe_tps = steady_avg_tps(moe_rows)
    base_val = ctrl_map[common_steps[0]]["val_loss"]
    c_last = ctrl_map[common_steps[-1]]
    m_last = moe_map[common_steps[-1]]

    ctrl_drop = c_last["val_loss"] - base_val
    moe_drop = m_last["val_loss"] - base_val
    pure_moe = m_last["val_loss"] - c_last["val_loss"]
    pct_extra = (ctrl_drop / moe_drop * 100.0) if moe_drop != 0 else 0.0
    pct_moe = (pure_moe / moe_drop * 100.0) if moe_drop != 0 else 0.0

    print(f"Step {common_steps[0]} baseline : val={base_val:.4f} (ppl={math.exp(base_val):.2f})")
    print(f"Step {common_steps[-1]} dense    : val={c_last['val_loss']:.4f} (ppl={math.exp(c_last['val_loss']):.2f}) | {ctrl_tps:,.0f} tok/s")
    print(f"Step {common_steps[-1]} MoE e4k2 : val={m_last['val_loss']:.4f} (ppl={math.exp(m_last['val_loss']):.2f}) | {moe_tps:,.0f} tok/s")
    print(f"Drop vs base     : dense={ctrl_drop:+.4f} ({pct_extra:.1f}%) | MoE={moe_drop:+.4f} | pure MoE={pure_moe:+.4f} ({pct_moe:.1f}%)")
    print(f"Speed ratio      : dense is {ctrl_tps / max(moe_tps, 1e-6):.2f}x faster")
    print("\nDomain gaps at final step (MoE - Dense; negative = MoE wins):")
    for key, label in [("val_en", "EN"), ("val_fr", "FR"), ("val_py", "PY")]:
        c_v = c_last[key]
        m_v = m_last[key]
        print(f"  {label}: dense={c_v:.4f} | MoE={m_v:.4f} | delta={m_v - c_v:+.4f}")

    # 2-panel ablation chart: (1) overall curves, (2) pure MoE - Dense delta by domain
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    c_steps = [r["step"] for r in ctrl_rows]
    m_steps = [r["step"] for r in moe_rows]
    ax1.plot(c_steps, [r["val_loss"] for r in ctrl_rows], marker="o", markersize=3.2, linewidth=1.7,
             label=f"Dense 124M ctrl ({c_last['val_loss']:.3f}, {ctrl_tps/1000:.1f}k tok/s)")
    ax1.plot(m_steps, [r["val_loss"] for r in moe_rows], marker="s", markersize=3.2, linewidth=1.7,
             label=f"MoE E=4 K=2 ({m_last['val_loss']:.3f}, {moe_tps/1000:.1f}k tok/s)")
    ax1.axhline(base_val, color="gray", linestyle="--", linewidth=1.1, label=f"Step 0 baseline ({base_val:.3f})")
    ax1.set_title("Matched +164M Token Continuation (Fresh AdamW, lr=1e-4→1e-5)")
    ax1.set_xlabel("Step (after 20k base run)")
    ax1.set_ylabel("Weighted validation loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    series = [
        ("val_loss", "Overall (weighted)", "#111111", 2.0, "-"),
        ("val_en", "EN (FineWeb-Edu)", "#1f77b4", 1.5, "-"),
        ("val_fr", "FR (FineWeb-2)", "#ff7f0e", 1.5, "-"),
        ("val_py", "Python (codeparrot-clean)", "#2ca02c", 1.5, "--"),
    ]
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1.2)
    for key, label, color, lw, ls in series:
        diffs = [moe_map[s][key] - ctrl_map[s][key] for s in common_steps]
        ax2.plot(common_steps, diffs, marker="o", markersize=2.8, linewidth=lw, linestyle=ls, color=color, label=label)
    ax2.set_title("Pure MoE Advantage (MoE − Dense Ctrl; lower = MoE better)")
    ax2.set_xlabel("Step (after 20k base run)")
    ax2.set_ylabel("Δ Validation loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()