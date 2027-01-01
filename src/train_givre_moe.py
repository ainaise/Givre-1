import argparse
import contextlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_givre import CONFIGS, GivreLLM, RMSNorm, SwiGLU, apply_rope, get_lr
from train_givre_124m import DOMAINS, MIX, atomic_save, get_mixed_batch, load_memmaps

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"
DATA_DIR = LAB / "data_124m"
CKPT_DIR = LAB / "checkpoints"
RUN_DIR = LAB / "runs"


class MoELayer(nn.Module):
    """Top-K Sparse Mixture of Experts wrapping duplicated SwiGLU experts."""
    def __init__(self, dim, d_ff, num_experts=4, top_k=2):
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.num_experts = num_experts
        self.top_k = top_k
        self.experts = nn.ModuleList([SwiGLU(dim, d_ff) for _ in range(num_experts)])
        self.router = nn.Linear(dim, num_experts, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        flat_x = x.reshape(-1, C)
        n_tokens = flat_x.size(0)

        # Compute routing probabilities in float32 for stability
        router_logits = self.router(flat_x)
        router_probs = F.softmax(router_logits.float(), dim=-1)
        topk_vals, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)
        # Renormalize selected weights to sum to 1 (preserves exact dense output at step 0)
        topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # Load-balancing auxiliary loss (Switch-style: 1.0 = perfectly balanced)
        counts = F.one_hot(topk_idx, num_classes=self.num_experts).float().sum(dim=(0, 1))
        frac_routed = counts / float(n_tokens * self.top_k)
        mean_prob = router_probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(frac_routed * mean_prob)

        out = torch.zeros_like(flat_x)
        for e_idx, expert in enumerate(self.experts):
            tok_pos, slot_pos = torch.where(topk_idx == e_idx)
            if tok_pos.numel() == 0:
                continue
            inp = flat_x.index_select(0, tok_pos)
            exp_out = expert(inp)
            w = topk_weights[tok_pos, slot_pos].unsqueeze(-1)
            contrib = (exp_out * w.to(exp_out.dtype)).to(out.dtype)
            out = out.index_add(0, tok_pos, contrib)

        return out.reshape(B, T, C), aux_loss, counts.detach()


class MoEBlock(nn.Module):
    def __init__(self, dim, n_heads, d_ff, num_experts, top_k):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = MoELayer(dim, d_ff, num_experts=num_experts, top_k=top_k)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(out)
        moe_out, aux_loss, counts = self.mlp(self.norm2(x))
        x = x + moe_out
        return x, aux_loss, counts


class GivreMoE(nn.Module):
    def __init__(self, c, num_experts=4, top_k=2, theta=10000.0):
        super().__init__()
        self.block_size = c["block_size"]
        self.vocab_size = c["vocab_size"]
        self.n_layers = c["n_layers"]
        self.num_experts = num_experts
        self.top_k = top_k

        head_dim = c["d_model"] // c["n_heads"]
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(self.block_size).float(), inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

        self.tok_emb = nn.Embedding(self.vocab_size, c["d_model"])
        self.blocks = nn.ModuleList([
            MoEBlock(c["d_model"], c["n_heads"], c["d_ff"], num_experts, top_k)
            for _ in range(c["n_layers"])
        ])
        self.norm = RMSNorm(c["d_model"])
        self.head = nn.Linear(c["d_model"], self.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.head.weight = self.tok_emb.weight  # weight tying

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_routing=False):
        x = self.tok_emb(idx)
        aux_losses = []
        routing_counts = []
        for blk in self.blocks:
            x, aux, counts = blk(x, self.cos, self.sin)
            aux_losses.append(aux)
            if return_routing:
                routing_counts.append(counts)
        logits = self.head(self.norm(x))
        ce_loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        aux_loss = torch.stack(aux_losses).mean()
        if return_routing:
            return logits, ce_loss, aux_loss, torch.stack(routing_counts)
        return logits, ce_loss, aux_loss


def upcycle_from_dense(moe_model, dense_sd):
    """Copy dense 124M weights into MoE; every expert starts as an exact copy."""
    with torch.no_grad():
        moe_model.tok_emb.weight.copy_(dense_sd["tok_emb.weight"])
        moe_model.norm.weight.copy_(dense_sd["norm.weight"])
        for i, blk in enumerate(moe_model.blocks):
            p = f"blocks.{i}."
            blk.norm1.weight.copy_(dense_sd[p + "norm1.weight"])
            blk.qkv.weight.copy_(dense_sd[p + "qkv.weight"])
            blk.proj.weight.copy_(dense_sd[p + "proj.weight"])
            blk.norm2.weight.copy_(dense_sd[p + "norm2.weight"])
            w1 = dense_sd[p + "mlp.w1.weight"]
            w2 = dense_sd[p + "mlp.w2.weight"]
            w3 = dense_sd[p + "mlp.w3.weight"]
            for expert in blk.mlp.experts:
                expert.w1.weight.copy_(w1)
                expert.w2.weight.copy_(w2)
                expert.w3.weight.copy_(w3)


@torch.no_grad()
def verify_upcycle(dense_sd, moe_model, cfg, val_mms, device):
    """Prove step-0 MoE outputs match dense 124M before training starts."""
    seq_len = min(64, cfg["block_size"])
    chunk = np.asarray(val_mms["en"][: seq_len + 1], dtype=np.int64)
    x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
    y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)

    dense_model = GivreLLM(cfg).to(device)
    dense_model.load_state_dict(dense_sd)
    dense_model.eval()
    moe_model.eval()

    d_logits, d_loss = dense_model(x, y)
    m_logits, m_loss, m_aux = moe_model(x, y)
    max_diff = (d_logits - m_logits).abs().max().item()

    print(
        f"Upcycle check (fp32): dense_loss={d_loss.item():.4f} | moe_loss={m_loss.item():.4f} | "
        f"max_logit_diff={max_diff:.2e} | init_aux={m_aux.item():.3f}"
    )
    del dense_model
    moe_model.train()
    if device == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def estimate_domain_losses_moe(model, val_mms, bs, block_size, device, use_bf16, iters=15):
    model.eval()
    rng = random.Random(1337)  # Matches train_givre_124m.py for apples-to-apples comparison
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    ce_results = {}
    aux_results = []
    routing_pct = {}

    for d in DOMAINS:
        mm = val_mms[d]
        losses = []
        counts_sum = torch.zeros(model.n_layers, model.num_experts, device=device)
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
                _, ce, aux, counts = model(x, y, return_routing=True)
            losses.append(ce.item())
            aux_results.append(aux.item())
            counts_sum += counts

        ce_results[d] = sum(losses) / len(losses)
        pct = (counts_sum / counts_sum.sum(dim=-1, keepdim=True).clamp(min=1.0)) * 100.0
        routing_pct[d] = [[round(v, 2) for v in row] for row in pct.cpu().tolist()]

    model.train()
    weighted_ce = sum(MIX[d] * ce_results[d] for d in DOMAINS)
    mean_aux = sum(aux_results) / len(aux_results)
    return weighted_ce, ce_results, mean_aux, routing_pct


def format_routing_summary(routing_pct):
    parts = []
    for d in DOMAINS:
        mat = np.asarray(routing_pct[d], dtype=np.float64)
        mean_pct = mat.mean(axis=0)
        nums = ",".join(f"{v:.0f}" for v in mean_pct)
        parts.append(f"{d}=[{nums}]")
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Sparse-upcycle Givre-1-124M into Givre-1-MoE")
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--aux-weight", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=1e-4, help="Lower peak LR since starting from trained 124M")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--dense-ckpt", type=str, default=str(CKPT_DIR / "givre_124m_best.pt"))
    parser.add_argument("--bench", action="store_true", help="Run speed/VRAM benchmark (saves nothing)")
    parser.add_argument("--bench-steps", type=int, default=30)
    args = parser.parse_args()

    cfg = dict(CONFIGS["124m"])
    cfg["max_steps"] = args.max_steps
    cfg["eval_every"] = args.eval_every
    cfg["batch_size"] = args.batch_size
    cfg["grad_accum"] = args.grad_accum

    dense_path = Path(args.dense_ckpt)
    if not dense_path.exists():
        raise FileNotFoundError(f"Missing dense checkpoint: {dense_path}")

    meta_path = DATA_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run src\\prepare_data_124m.py first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tok_name = meta["tokenizer"]

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"e{args.num_experts}k{args.top_k}"
    ckpt_path = CKPT_DIR / f"givre_moe_{tag}.pt"
    best_ckpt_path = CKPT_DIR / f"givre_moe_{tag}_best.pt"
    metrics_path = RUN_DIR / f"metrics_moe_{tag}.jsonl"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda" and torch.cuda.is_bf16_supported())
    tok_per_step = cfg["batch_size"] * cfg["grad_accum"] * cfg["block_size"]

    print(f"Givre-1-MoE ({args.num_experts} experts, top-{args.top_k}) | Device: {device} | bf16: {use_bf16}")
    print(f"bs={cfg['batch_size']} x grad_accum={cfg['grad_accum']} x seq={cfg['block_size']} = {tok_per_step:,} tok/step")
    print(f"lr={args.lr:.1e} | aux_weight={args.aux_weight} | max_steps={args.max_steps:,} | Tokenizer: {tok_name}")

    train_mms, val_mms = load_memmaps(DATA_DIR)
    model = GivreMoE(cfg, num_experts=args.num_experts, top_k=args.top_k).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    ffn_per_expert = sum(p.numel() for p in model.blocks[0].mlp.experts[0].parameters())
    active_params = total_params - cfg["n_layers"] * (args.num_experts - args.top_k) * ffn_per_expert
    print(f"Parameters: {total_params / 1e6:.2f}M total | {active_params / 1e6:.2f}M active/token")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    start_step = 0
    best_val = float("inf")
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    if not args.bench and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt.get("best_val", float("inf"))
        print(f"Resumed {ckpt_path.name} from step {start_step} (best_val={best_val:.3f})")
    else:
        print(f"Upcycling from {dense_path.name}...")
        dense_ckpt = torch.load(dense_path, map_location="cpu", weights_only=True)
        dense_sd = dense_ckpt["model"]
        upcycle_from_dense(model, dense_sd)
        verify_upcycle(dense_sd, model, cfg, val_mms, device)
        del dense_ckpt, dense_sd

    if args.bench:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        warmup = 5
        total = max(warmup + 5, args.bench_steps)
        t_bench = None
        bench_tokens = 0
        print(f"\nRunning {total}-step MoE benchmark (first {warmup} steps = ROCm warmup)...")

        for step in range(total):
            optimizer.zero_grad(set_to_none=True)
            ce_accum = 0.0
            aux_accum = 0.0
            for _ in range(cfg["grad_accum"]):
                x, y = get_mixed_batch(train_mms, cfg["batch_size"], cfg["block_size"], MIX, device)
                with amp:
                    _, ce, aux = model(x, y)
                    loss = (ce + args.aux_weight * aux) / cfg["grad_accum"]
                loss.backward()
                ce_accum += ce.item() / cfg["grad_accum"]
                aux_accum += aux.item() / cfg["grad_accum"]
                if step >= warmup:
                    bench_tokens += x.numel()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step == warmup - 1:
                if device == "cuda":
                    torch.cuda.synchronize()
                t_bench = time.time()
            if step in (0, warmup, total - 1):
                print(f"  bench step {step + 1:3d}/{total} | ce={ce_accum:.3f} | aux={aux_accum:.3f}")

        if device == "cuda":
            torch.cuda.synchronize()
        dt = max(time.time() - t_bench, 1e-6)
        tps = bench_tokens / dt
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0
        est_hours = (args.max_steps * tok_per_step) / max(tps, 1.0) / 3600.0
        print(f"\n--- MoE Benchmark Result ({tag}) ---")
        print(f"Steady speed : {tps:,.0f} tok/s")
        print(f"Peak VRAM    : {peak_gb:.2f} GiB")
        print(f"Est. {args.max_steps} run : ~{est_hours:.2f} hours ({args.max_steps * tok_per_step / 1e6:.0f}M tokens)")
        return

    # Log step-0 baseline right after upcycling so we can compare straight against dense 124M
    if start_step == 0:
        val_loss, dom_vals, val_aux, routing_pct = estimate_domain_losses_moe(
            model, val_mms, args.eval_batch_size, cfg["block_size"], device, use_bf16, iters=15
        )
        best_val = val_loss
        print(
            f"step     0/{args.max_steps} | val={val_loss:.3f} "
            f"(en={dom_vals['en']:.3f}, fr={dom_vals['fr']:.3f}, py={dom_vals['py']:.3f}) | "
            f"aux={val_aux:.3f} | {format_routing_summary(routing_pct)} *INIT*"
        )
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "step": 0,
                "train_loss": None,
                "aux_loss": round(val_aux, 4),
                "val_loss": round(val_loss, 4),
                "val_en": round(dom_vals["en"], 4),
                "val_fr": round(dom_vals["fr"], 4),
                "val_py": round(dom_vals["py"], 4),
                "lr": 0.0,
                "tok_per_sec": 0.0,
                "routing_pct": routing_pct,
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
            ce_accum = 0.0
            aux_accum = 0.0
            for _ in range(cfg["grad_accum"]):
                x, y = get_mixed_batch(train_mms, cfg["batch_size"], cfg["block_size"], MIX, device)
                with amp:
                    _, ce, aux = model(x, y)
                    loss = (ce + args.aux_weight * aux) / cfg["grad_accum"]
                loss.backward()
                ce_accum += ce.item() / cfg["grad_accum"]
                aux_accum += aux.item() / cfg["grad_accum"]
                tokens_seen += x.numel()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            completed_steps = step + 1

            if completed_steps % args.eval_every == 0 or completed_steps == args.max_steps:
                dt = max(time.time() - t0, 1e-6)
                tps = tokens_seen / dt
                val_loss, dom_vals, val_aux, routing_pct = estimate_domain_losses_moe(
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
                        "routing_pct": routing_pct,
                        "mode": f"moe_{tag}",
                        "cfg": cfg,
                        "num_experts": args.num_experts,
                        "top_k": args.top_k,
                        "tokenizer": tok_name,
                        "mix": MIX,
                    }, best_ckpt_path)

                marker = " *BEST*" if is_best else ""
                print(
                    f"step {completed_steps:5d}/{args.max_steps} | train={ce_accum:.3f} | "
                    f"val={val_loss:.3f} (en={dom_vals['en']:.3f}, fr={dom_vals['fr']:.3f}, py={dom_vals['py']:.3f}) | "
                    f"aux={val_aux:.3f} | {format_routing_summary(routing_pct)} | "
                    f"lr={lr:.2e} | {tps:,.0f} tok/s{marker}"
                )

                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "step": completed_steps,
                        "train_loss": round(ce_accum, 4),
                        "aux_loss": round(val_aux, 4),
                        "val_loss": round(val_loss, 4),
                        "val_en": round(dom_vals["en"], 4),
                        "val_fr": round(dom_vals["fr"], 4),
                        "val_py": round(dom_vals["py"], 4),
                        "lr": lr,
                        "tok_per_sec": round(tps, 1),
                        "routing_pct": routing_pct,
                    }) + "\n")

                atomic_save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": completed_steps,
                    "best_val": best_val,
                    "mode": f"moe_{tag}",
                    "cfg": cfg,
                    "num_experts": args.num_experts,
                    "top_k": args.top_k,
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
                "mode": f"moe_{tag}",
                "cfg": cfg,
                "num_experts": args.num_experts,
                "top_k": args.top_k,
                "tokenizer": tok_name,
                "mix": MIX,
            }, ckpt_path)
            print("Saved safely. Re-run the exact same command to resume.")


if __name__ == "__main__":
    main()