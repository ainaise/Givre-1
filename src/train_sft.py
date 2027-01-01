import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from train_givre import CONFIGS, GivreLLM, get_lr
from train_givre_124m import atomic_save
from train_givre_moe import GivreMoE

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"
SFT_DIR = LAB / "data_sft"
CKPT_DIR = LAB / "checkpoints"
RUN_DIR = LAB / "runs"


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_epoch_batches(examples, batch_size, rng):
    keyed = [(len(ex["prompt_ids"]) + len(ex["resp_ids"]) + rng.randint(-32, 32), ex) for ex in examples]
    keyed.sort(key=lambda t: t[0])
    batches = [[ex for _, ex in keyed[i : i + batch_size]] for i in range(0, len(keyed), batch_size)]
    rng.shuffle(batches)
    return batches


def collate_batch(batch, pad_id, max_seq_len, device):
    seqs, lbls = [], []
    for ex in batch:
        full = (ex["prompt_ids"] + ex["resp_ids"])[: max_seq_len + 1]
        p_len = min(len(ex["prompt_ids"]), len(full))
        lbl = ([-100] * p_len) + full[p_len:]
        seqs.append(full)
        lbls.append(lbl)

    raw_max = max(len(s) for s in seqs)
    # Pad to multiple of 8 for bf16 efficiency, capped at block_size + 1
    target_len = min(max_seq_len + 1, max(2, ((raw_max + 7) // 8) * 8))

    xs, ys = [], []
    for s, l in zip(seqs, lbls):
        pad_n = target_len - len(s)
        if pad_n > 0:
            s = s + [pad_id] * pad_n
            l = l + [-100] * pad_n
        xs.append(s[:-1])
        ys.append(l[1:])

    x = torch.tensor(xs, dtype=torch.long, device=device)
    y = torch.tensor(ys, dtype=torch.long, device=device)
    return x, y


@torch.no_grad()
def evaluate_sft(model, is_moe, val_items, batch_size, pad_id, max_seq_len, device, use_bf16):
    model.eval()
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    dom_loss_sum = {}
    dom_tok_sum = {}
    aux_vals = []

    by_dom = {}
    for ex in val_items:
        by_dom.setdefault(ex["domain"], []).append(ex)

    for dom, items in sorted(by_dom.items()):
        loss_sum = 0.0
        tok_sum = 0
        for i in range(0, len(items), batch_size):
            x, y = collate_batch(items[i : i + batch_size], pad_id, max_seq_len, device)
            n_valid = int((y != -100).sum().item())
            if n_valid == 0:
                continue
            with amp:
                if is_moe:
                    logits, _, aux = model(x)
                    aux_vals.append(aux.item())
                else:
                    logits, _ = model(x)
                ce_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
            loss_sum += ce_sum.item()
            tok_sum += n_valid
        dom_loss_sum[dom] = loss_sum
        dom_tok_sum[dom] = tok_sum

    model.train()
    total_loss = sum(dom_loss_sum.values())
    total_tok = max(1, sum(dom_tok_sum.values()))
    overall_ce = total_loss / total_tok
    dom_ce = {d: dom_loss_sum[d] / max(1, dom_tok_sum[d]) for d in dom_loss_sum if dom_tok_sum[d] > 0}
    mean_aux = sum(aux_vals) / len(aux_vals) if aux_vals else None
    return overall_ce, dom_ce, mean_aux


def main():
    parser = argparse.ArgumentParser(description="Bilingual SFT trainer for Givre-1 (dense or MoE)")
    parser.add_argument("--base-ckpt", type=str, default=str(CKPT_DIR / "givre_moe_e4k2_best.pt"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--aux-weight", type=float, default=0.01, help="MoE load-balancing weight")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", type=str, default="", help="Optional suffix so prior SFT checkpoints are kept")
    args = parser.parse_args()

    meta_path = SFT_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run src\\prepare_sft.py first.")
    sft_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tok_name = sft_meta["tokenizer"]
    pad_id = int(sft_meta["pad_id"])
    max_seq_len = int(sft_meta["max_seq_len"])

    train_items = load_jsonl(SFT_DIR / "train.jsonl")
    val_items = load_jsonl(SFT_DIR / "val.jsonl")
    if not train_items or not val_items:
        raise ValueError("SFT train.jsonl or val.jsonl is empty.")

    base_path = Path(args.base_ckpt)
    if not base_path.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {base_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda" and torch.cuda.is_bf16_supported())
    ckpt = torch.load(base_path, map_location=device, weights_only=True)
    cfg = dict(ckpt.get("cfg", CONFIGS["124m"]))
    is_moe = "num_experts" in ckpt

    if is_moe:
        model = GivreMoE(cfg, num_experts=ckpt["num_experts"], top_k=ckpt["top_k"]).to(device)
        arch_tag = f"moe_e{ckpt['num_experts']}k{ckpt['top_k']}"
    else:
        model = GivreLLM(cfg).to(device)
        arch_tag = ckpt.get("mode", "124m")

    model.load_state_dict(ckpt["model"])
    base_val = ckpt.get("val_loss")
    del ckpt

    tok_path = LAB / tok_name
    _ = Tokenizer.from_file(str(tok_path))  # verify tokenizer exists

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.run_tag}" if args.run_tag else ""
    best_ckpt_path = CKPT_DIR / f"givre_sft_{arch_tag}{suffix}_best.pt"
    last_ckpt_path = CKPT_DIR / f"givre_sft_{arch_tag}{suffix}.pt"
    metrics_path = RUN_DIR / f"metrics_sft_{arch_tag}{suffix}.jsonl"

    rng = random.Random(args.seed)
    steps_per_epoch = math.ceil(math.ceil(len(train_items) / args.batch_size) / args.grad_accum)
    max_steps = args.epochs * steps_per_epoch

    print(
        f"Givre-1 SFT ({arch_tag}{suffix}) | Base: {base_path.name} (pretrain val={base_val:.3f})"
        if isinstance(base_val, (int, float))
        else f"Givre-1 SFT ({arch_tag}{suffix}) | Base: {base_path.name}"
    )
    print(f"Device: {device} | bf16: {use_bf16} | Tokenizer: {tok_name}")
    print(f"Examples: train={len(train_items):,}, val={len(val_items):,} | Epochs: {args.epochs} (~{max_steps} steps)")
    print(f"bs={args.batch_size} x grad_accum={args.grad_accum} | lr={args.lr:.1e} | wd={args.weight_decay}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    def save_payload(step_num, val_ce, dom_ce, include_opt=False):
        payload = {
            "model": model.state_dict(),
            "step": step_num,
            "val_loss": val_ce,
            "val_domains": dom_ce,
            "mode": f"sft_{arch_tag}{suffix}",
            "cfg": cfg,
            "tokenizer": tok_name,
            "chat_template": "user_assistant_v1",
            "sft_user_tag": sft_meta["user_tag"],
            "sft_asst_tag": sft_meta["asst_tag"],
        }
        if is_moe:
            payload["num_experts"] = model.num_experts
            payload["top_k"] = model.top_k
        if include_opt:
            payload["optimizer"] = optimizer.state_dict()
        return payload

    # Step-0 baseline (before any SFT updates)
    val_ce, dom_ce, val_aux = evaluate_sft(
        model, is_moe, val_items, args.batch_size, pad_id, max_seq_len, device, use_bf16
    )
    best_val = val_ce
    dom_str = ", ".join(f"{k}={v:.3f}" for k, v in sorted(dom_ce.items()))
    aux_str = f" | aux={val_aux:.3f}" if val_aux is not None else ""
    print(f"step    0/{max_steps} | val={val_ce:.3f} ({dom_str}){aux_str} *INIT*")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "step": 0,
            "train_loss": None,
            "val_loss": round(val_ce, 4),
            "val_domains": {k: round(v, 4) for k, v in dom_ce.items()},
            "aux_loss": round(val_aux, 4) if val_aux is not None else None,
            "lr": 0.0,
            "tok_per_sec": 0.0,
        }) + "\n")

    global_step = 0
    t0 = time.time()
    tokens_seen = 0

    try:
        for epoch in range(args.epochs):
            epoch_batches = make_epoch_batches(train_items, args.batch_size, rng)
            for i in range(0, len(epoch_batches), args.grad_accum):
                chunk = epoch_batches[i : i + args.grad_accum]
                prepped = []
                total_valid = 0
                for b in chunk:
                    x, y = collate_batch(b, pad_id, max_seq_len, device)
                    n_valid = int((y != -100).sum().item())
                    if n_valid > 0:
                        prepped.append((x, y, n_valid))
                        total_valid += n_valid
                if not prepped or total_valid == 0:
                    continue

                lr = get_lr(global_step, max_steps, args.lr)
                for g in optimizer.param_groups:
                    g["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                ce_sum_step = 0.0
                aux_sum_step = 0.0

                for x, y, _ in prepped:
                    with amp:
                        if is_moe:
                            logits, _, aux = model(x)
                        else:
                            logits, _ = model(x)
                            aux = None
                        ce_sum = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            y.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        scaled_ce = ce_sum / total_valid
                        loss = scaled_ce if aux is None else (scaled_ce + (args.aux_weight / len(prepped)) * aux)
                    loss.backward()
                    ce_sum_step += ce_sum.item()
                    if aux is not None:
                        aux_sum_step += aux.item() / len(prepped)
                    tokens_seen += x.numel()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                global_step += 1
                train_ce = ce_sum_step / total_valid

                if global_step % args.eval_every == 0 or global_step == max_steps:
                    dt = max(time.time() - t0, 1e-6)
                    tps = tokens_seen / dt
                    val_ce, dom_ce, val_aux = evaluate_sft(
                        model, is_moe, val_items, args.batch_size, pad_id, max_seq_len, device, use_bf16
                    )
                    is_best = val_ce < best_val
                    if is_best:
                        best_val = val_ce
                        atomic_save(save_payload(global_step, val_ce, dom_ce, include_opt=False), best_ckpt_path)

                    marker = " *BEST*" if is_best else ""
                    dom_str = ", ".join(f"{k}={v:.3f}" for k, v in sorted(dom_ce.items()))
                    aux_str = f" | aux={val_aux:.3f}" if val_aux is not None else ""
                    print(
                        f"step {global_step:4d}/{max_steps} (ep {epoch + 1}) | train={train_ce:.3f} | "
                        f"val={val_ce:.3f} ({dom_str}){aux_str} | lr={lr:.2e} | {tps:,.0f} tok/s{marker}"
                    )

                    with open(metrics_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "step": global_step,
                            "train_loss": round(train_ce, 4),
                            "val_loss": round(val_ce, 4),
                            "val_domains": {k: round(v, 4) for k, v in dom_ce.items()},
                            "aux_loss": round(val_aux, 4) if val_aux is not None else None,
                            "lr": lr,
                            "tok_per_sec": round(tps, 1),
                        }) + "\n")

                    atomic_save(save_payload(global_step, val_ce, dom_ce, include_opt=True), last_ckpt_path)
                    t0, tokens_seen = time.time(), 0

    except KeyboardInterrupt:
        print(f"\nInterrupted at step {global_step}. Saving last checkpoint -> {last_ckpt_path.name}")
        atomic_save(save_payload(global_step, best_val, {}, include_opt=True), last_ckpt_path)
        return

    print(f"\nDone! Best SFT val loss: {best_val:.3f} -> {best_ckpt_path.name}")


if __name__ == "__main__":
    main()