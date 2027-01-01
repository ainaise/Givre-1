import argparse
import contextlib
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from train_givre import CONFIGS, GivreLLM
from train_givre_moe import GivreMoE

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"
CKPT_DIR = LAB / "checkpoints"


def longest_suffix_prefix(text, target):
    max_k = min(len(text), len(target) - 1)
    for k in range(max_k, 0, -1):
        if target.startswith(text[-k:]):
            return k
    return 0


@torch.no_grad()
def stream_generate(
    model, tok, prompt, max_new_tokens, temperature, top_k, rep_penalty,
    device, use_bf16, is_chat=False, stop_marker="### User:",
):
    eos_id = tok.token_to_id("<|eos|>")
    prompt_ids = tok.encode(prompt).ids
    if not prompt_ids:
        return

    all_ids = list(prompt_ids)
    gen_ids = []
    idx = torch.tensor([all_ids], dtype=torch.long, device=device)
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    if is_chat:
        prev_text = ""
        print("Givre-1 > ", end="", flush=True)
    else:
        prev_text = tok.decode(prompt_ids)
        print(f"Givre-1 > {prev_text}", end="", flush=True)

    full_text = prev_text
    stopped = False

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        with amp:
            out = model(idx_cond)
            logits = out[0] if isinstance(out, tuple) else out
        logits = logits[:, -1, :].float()

        if rep_penalty != 1.0:
            seen = torch.tensor(list(set(all_ids[-64:])), device=device, dtype=torch.long)
            seen_logits = logits[0, seen]
            logits[0, seen] = torch.where(
                seen_logits > 0, seen_logits / rep_penalty, seen_logits * rep_penalty
            )

        logits = logits / max(temperature, 1e-5)
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        next_id = next_tok.item()

        if eos_id is not None and next_id == eos_id:
            break

        all_ids.append(next_id)
        gen_ids.append(next_id)
        idx = torch.cat((idx, next_tok), dim=1)
        full_text = tok.decode(gen_ids) if is_chat else tok.decode(all_ids)

        if full_text.endswith("\ufffd"):
            continue

        if is_chat and stop_marker:
            stop_pos = full_text.find(stop_marker)
            if stop_pos != -1:
                if stop_pos > len(prev_text):
                    print(full_text[len(prev_text):stop_pos], end="", flush=True)
                prev_text = full_text[:stop_pos]
                stopped = True
                break
            hold = longest_suffix_prefix(full_text, stop_marker)
            safe_end = len(full_text) - hold
            if safe_end > len(prev_text):
                print(full_text[len(prev_text):safe_end], end="", flush=True)
                prev_text = full_text[:safe_end]
        elif len(full_text) >= len(prev_text):
            print(full_text[len(prev_text):], end="", flush=True)
            prev_text = full_text

    if not stopped and len(full_text) > len(prev_text):
        tail_source = full_text.split(stop_marker, 1)[0] if (is_chat and stop_marker) else full_text
        if len(tail_source) > len(prev_text):
            print(tail_source[len(prev_text):], end="", flush=True)
    print()


def resolve_checkpoint(mode, explicit_ckpt):
    if explicit_ckpt:
        return Path(explicit_ckpt)
    if mode == "sft":
        candidates = [
            CKPT_DIR / "givre_sft_moe_e4k2_best.pt",
            CKPT_DIR / "givre_sft_moe_e4k2.pt",
            CKPT_DIR / "givre_sft_124m_ctrl_best.pt",
            CKPT_DIR / "givre_sft_124m_best.pt",
        ]
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]
    if mode == "moe":
        best_path = CKPT_DIR / "givre_moe_e4k2_best.pt"
        return best_path if best_path.exists() else CKPT_DIR / "givre_moe_e4k2.pt"
    best_path = CKPT_DIR / f"givre_{mode}_best.pt"
    return best_path if best_path.exists() else CKPT_DIR / f"givre_{mode}.pt"


def main():
    mode_choices = list(CONFIGS.keys()) + ["124m_ctrl", "moe", "sft"]
    parser = argparse.ArgumentParser(description="Interactive tester for Givre-1 (base & SFT chat)")
    parser.add_argument("--mode", choices=mode_choices, default="sft")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional explicit checkpoint path")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--rep-penalty", type=float, default=1.1, help="1.0 disables penalty")
    parser.add_argument("--raw", action="store_true", help="Disable chat template even on SFT checkpoints")
    args = parser.parse_args()

    ckpt_path = resolve_checkpoint(args.mode, args.ckpt)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda" and torch.cuda.is_bf16_supported())
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    fallback_cfg = "124m" if args.mode in ("sft", "moe", "124m_ctrl") else args.mode
    cfg = ckpt.get("cfg", CONFIGS[fallback_cfg])
    tok_name = ckpt.get("tokenizer", f"givre_tok_{cfg['vocab_size']}.json")
    tok_path = LAB / tok_name
    if not tok_path.exists():
        print(f"Tokenizer not found: {tok_path}")
        return

    tok = Tokenizer.from_file(str(tok_path))
    if "num_experts" in ckpt:
        model = GivreMoE(cfg, num_experts=ckpt["num_experts"], top_k=ckpt["top_k"]).to(device)
        arch = f"MoE E={ckpt['num_experts']} K={ckpt['top_k']}"
    else:
        model = GivreLLM(cfg).to(device)
        arch = "Dense"

    model.load_state_dict(ckpt["model"])
    model.eval()

    is_chat = ("chat_template" in ckpt) and (not args.raw)
    user_tag = ckpt.get("sft_user_tag", "### User:\n")
    asst_tag = ckpt.get("sft_asst_tag", "\n### Assistant:\n")
    stop_marker = user_tag.strip()

    val_info = f", val={ckpt['val_loss']:.3f}" if "val_loss" in ckpt else ""
    dom_info = ""
    if "val_domains" in ckpt and ckpt["val_domains"]:
        dom_str = ", ".join(f"{k}={v:.3f}" for k, v in sorted(ckpt["val_domains"].items()))
        dom_info = f" [{dom_str}]"

    kind = "SFT Chat" if is_chat else "Base Completion"
    print(f"Loaded {ckpt_path.name} ({arch}, {kind}, step {ckpt.get('step', '?')}{val_info}{dom_info})")
    print(f"Tokenizer: {tok_name} | Device: {device} | temp={args.temperature} | rep_penalty={args.rep_penalty}")
    print("Type 'quit' to exit.")

    while True:
        try:
            prompt = input("\nYou > " if is_chat else "\nPrompt > ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if not prompt.strip():
            continue
        if prompt.strip().lower() in ("quit", "exit"):
            break
        formatted = f"{user_tag}{prompt.strip()}{asst_tag}" if is_chat else prompt
        stream_generate(
            model, tok, formatted, args.max_tokens, args.temperature, args.top_k,
            args.rep_penalty, device, use_bf16, is_chat=is_chat, stop_marker=stop_marker,
        )


if __name__ == "__main__":
    main()