import contextlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

# Switch MODE: "tiny" (sanity check) -> "36m" (scaled TinyStories) -> "124m" (Stage 3 base model)
MODE = "36m"
CONFIGS = {
    "tiny": dict(d_model=128, n_layers=4, n_heads=4, d_ff=384, block_size=128, vocab_size=4096,
                 batch_size=16, grad_accum=1, max_steps=600, eval_every=100, lr=6e-4,
                 dataset_split="train[:20000]"),
    "36m":  dict(d_model=512, n_layers=6, n_heads=8, d_ff=1408, block_size=512, vocab_size=32000,
                 batch_size=8, grad_accum=4, max_steps=5000, eval_every=250, lr=5e-4,
                 dataset_split="train[:500000]"),
    "124m": dict(d_model=768, n_layers=14, n_heads=12, d_ff=2048, block_size=1024, vocab_size=32000,
                 batch_size=4, grad_accum=8, max_steps=20000, eval_every=500, lr=3e-4,
                 dataset_split="train[:500000]"),
}

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"


# 1. Dataset, Cache & Byte-Level BPE Tokenizer
def prepare_data_and_tokenizer(cfg, tok_path, lab_dir):
    split_name = cfg["dataset_split"]
    safe_split = split_name.replace("[:", "_").replace(":", "_").replace("[", "_").replace("]", "")
    cache_path = lab_dir / f"tinystories_{safe_split}_v{cfg['vocab_size']}.pt"

    if tok_path.exists() and cache_path.exists():
        print(f"Loading cached tokens from {cache_path.name}...")
        tok = Tokenizer.from_file(str(tok_path))
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
    else:
        print(f"Loading TinyStories ({split_name})...")
        ds = load_dataset("roneneldan/TinyStories", split=split_name)
        texts = [row["text"] for row in ds if row["text"] and row["text"].strip()]

        if tok_path.exists():
            tok = Tokenizer.from_file(str(tok_path))
        else:
            print(f"Training ByteLevel BPE tokenizer (vocab={cfg['vocab_size']})...")
            tok = Tokenizer(BPE(unk_token="<|pad|>"))
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tok.decoder = ByteLevelDecoder()
            trainer = BpeTrainer(
                vocab_size=cfg["vocab_size"],
                special_tokens=["<|pad|>", "<|bos|>", "<|eos|>"],
            )
            tok.train_from_iterator(texts[:50000], trainer=trainer)
            tok.save(str(tok_path))

        print(f"Tokenizing {len(texts):,} stories (cached for future runs)...")
        eos_id = tok.token_to_id("<|eos|>")
        chunks = []
        batch_sz = 10000
        for i in range(0, len(texts), batch_sz):
            chunk_ids = []
            for enc in tok.encode_batch(texts[i:i + batch_sz]):
                chunk_ids.extend(enc.ids)
                chunk_ids.append(eos_id)
            chunks.append(torch.tensor(chunk_ids, dtype=torch.int32))
        data = torch.cat(chunks)
        torch.save(data, cache_path)

    split = int(0.9 * len(data))  # 90% train, 10% unseen validation text
    print(f"Total tokens: {len(data):,} (train={split:,}, val={len(data) - split:,})")
    return tok, data[:split], data[split:]


# 2. Modern Transformer Core (RMSNorm + RoPE + SwiGLU + SDPA)
class RMSNorm(nn.Module):
    """Keeps numbers stable across layers faster than classic LayerNorm."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x, cos, sin):
    """Rotates Q/K vectors so the model understands word order and distance."""
    T = x.size(2)
    c = cos[:T].to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(x.dtype).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    """Gated feed-forward layer (Stage 4 duplicates this into 16 experts)."""
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    """One Transformer layer: Self-Attention + Feed-Forward with residual skips."""
    def __init__(self, dim, n_heads, d_ff):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, d_ff)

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
        x = x + self.mlp(self.norm2(x))
        return x


class GivreLLM(nn.Module):
    def __init__(self, c, theta=10000.0):
        super().__init__()
        self.block_size = c["block_size"]
        self.vocab_size = c["vocab_size"]
        head_dim = c["d_model"] // c["n_heads"]
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(self.block_size).float(), inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

        self.tok_emb = nn.Embedding(self.vocab_size, c["d_model"])
        self.blocks = nn.ModuleList([Block(c["d_model"], c["n_heads"], c["d_ff"]) for _ in range(c["n_layers"])])
        self.norm = RMSNorm(c["d_model"])
        self.head = nn.Linear(c["d_model"], self.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.head.weight = self.tok_emb.weight  # weight tying saves memory

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=80, temperature=0.8, top_k=40, eos_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            if eos_id is not None and next_tok.item() == eos_id:
                break
            idx = torch.cat((idx, next_tok), dim=1)
        self.train()
        return idx


# 3. Batching, LR Schedule & Evaluation
def get_batch(split_data, bs, block_size, device):
    ix = torch.randint(len(split_data) - block_size - 1, (bs,))
    x = torch.stack([split_data[i:i + block_size] for i in ix]).to(device=device, dtype=torch.long)
    y = torch.stack([split_data[i + 1:i + 1 + block_size] for i in ix]).to(device=device, dtype=torch.long)
    return x, y


def get_lr(step, max_steps, max_lr):
    """Warm up gently, then decay smoothly (cosine schedule)."""
    warmup = max(10, int(0.05 * max_steps))
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss(model, val_data, bs, block_size, device, use_bf16, iters=20):
    model.eval()
    losses = []
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    for _ in range(iters):
        x, y = get_batch(val_data, bs, block_size, device)
        with amp:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# 4. Main Training Loop with Resumable + Best Checkpoints
def main():
    cfg = CONFIGS[MODE]
    ckpt_dir = LAB / "checkpoints"
    run_dir = LAB / "runs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    tok_path = LAB / f"givre_tok_{cfg['vocab_size']}.json"
    metrics_path = run_dir / f"metrics_{MODE}.jsonl"
    ckpt_path = ckpt_dir / f"givre_{MODE}.pt"
    best_ckpt_path = ckpt_dir / f"givre_{MODE}_best.pt"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda" and torch.cuda.is_bf16_supported())
    print(f"Givre-1 | Mode: {MODE} | Device: {device} | bf16: {use_bf16} | Split: {cfg['dataset_split']}")

    tok, train_data, val_data = prepare_data_and_tokenizer(cfg, tok_path, LAB)
    model = GivreLLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.1, betas=(0.9, 0.95))
    start_step = 0
    best_val = float("inf")
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt.get("best_val", float("inf"))
        print(f"Resumed from step {start_step} (best_val={best_val:.3f})")

    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    eval_iters = 20 if device == "cuda" else 10
    t0 = time.time()
    tokens_seen = 0

    for step in range(start_step, cfg["max_steps"]):
        lr = get_lr(step, cfg["max_steps"], cfg["lr"])
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(cfg["grad_accum"]):
            x, y = get_batch(train_data, cfg["batch_size"], cfg["block_size"], device)
            with amp:
                _, loss = model(x, y)
                loss = loss / cfg["grad_accum"]
            loss.backward()
            loss_accum += loss.item()
            tokens_seen += x.numel()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % cfg["eval_every"] == 0 or step == 0 or (step + 1) == cfg["max_steps"]:
            dt = max(time.time() - t0, 1e-6)
            tps = tokens_seen / dt
            val_loss = estimate_loss(model, val_data, cfg["batch_size"], cfg["block_size"], device, use_bf16, iters=eval_iters)

            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
                torch.save({
                    "model": model.state_dict(),
                    "step": step + 1,
                    "val_loss": val_loss,
                    "mode": MODE,
                    "cfg": cfg,
                }, best_ckpt_path)

            marker = " *BEST*" if is_best else ""
            print(f"step {step+1:5d}/{cfg['max_steps']} | train={loss_accum:.3f} | val={val_loss:.3f} | lr={lr:.2e} | {tps:,.0f} tok/s{marker}")

            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": step + 1,
                    "train_loss": round(loss_accum, 4),
                    "val_loss": round(val_loss, 4),
                    "lr": lr,
                    "tok_per_sec": round(tps, 1),
                }) + "\n")

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step + 1,
                "best_val": best_val,
                "mode": MODE,
                "cfg": cfg,
            }, ckpt_path)
            t0, tokens_seen = time.time(), 0

    if best_ckpt_path.exists():
        best = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best["model"])
        print(f"\n--- Givre-1 Sample (best checkpoint: step {best['step']}, val={best['val_loss']:.3f}) ---")
    else:
        print("\n--- Givre-1 Sample ---")

    eos_id = tok.token_to_id("<|eos|>")
    prompt = "Once upon a time, there was a tiny robot"
    ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=80, temperature=0.8, top_k=40, eos_id=eos_id)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()