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


@torch.no_grad()
def stream_generate(model, tok, prompt, max_new_tokens, temperature, top_k, rep_penalty, device, use_bf16):
    eos_id = tok.token_to_id("<|eos|>")
    prompt_ids = tok.encode(prompt).ids
    if not prompt_ids:
        return

    all_ids = list(prompt_ids)
    idx = torch.tensor([all_ids], dtype=torch.long, device=device)
    amp = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    prev_text = tok.decode(prompt_ids)
    full_text = prev_text
    print(f"Givre-1 > {prev_text}", end="", flush=True)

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
        idx = torch.cat((idx, next_tok), dim=1)
        full_text = tok.decode(all_ids)
        if not full_text.endswith("\ufffd") and len(full_text) >= len(prev_text):
            print(full_text[len(prev_text):], end="", flush=True)
            prev_text = full_text

    if len(full_text) > len(prev_text):
        print(full_text[len(prev_text):], end="", flush=True)
    print()


def main():
    mode_choices = list(CONFIGS.keys()) + ["moe"]
    parser = argparse.ArgumentParser(description="Interactive prompt tester for Givre-1 (dense & MoE)")
    parser.add_argument("--mode", choices=mode_choices, default="moe")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional explicit checkpoint path")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--rep-penalty", type=float, default=1.15, help="1.0 disables penalty")
    args = parser.parse_args()

    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    elif args.mode == "moe":
        best_path = CKPT_DIR / "givre_moe_e4k2_best.pt"
        last_path = CKPT_DIR / "givre_moe_e4k2.pt"
        ckpt_path = best_path if best_path.exists() else last_path
    else:
        best_path = CKPT_DIR / f"givre_{args.mode}_best.pt"
        last_path = CKPT_DIR / f"givre_{args.mode}.pt"
        ckpt_path = best_path if best_path.exists() else last_path

    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda" and torch.cuda.is_bf16_supported())
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    cfg = ckpt.get("cfg", CONFIGS["124m" if args.mode == "moe" else args.mode])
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

    val_info = f", val={ckpt['val_loss']:.3f}" if "val_loss" in ckpt else ""
    dom_info = ""
    if "val_domains" in ckpt:
        vd = ckpt["val_domains"]
        dom_info = f" [en={vd['en']:.3f}, fr={vd['fr']:.3f}, py={vd['py']:.3f}]"

    print(f"Loaded {ckpt_path.name} ({arch}, step {ckpt.get('step', '?')}{val_info}{dom_info})")
    print(f"Tokenizer: {tok_name} | Device: {device} | bf16={use_bf16} | rep_penalty={args.rep_penalty}")
    print("Note: Givre-1 is a base completion model (not instruction-tuned yet).")
    print("Type 'quit' to exit.")

    while True:
        try:
            prompt = input("\nPrompt > ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if not prompt.strip():
            continue
        if prompt.strip().lower() in ("quit", "exit"):
            break
        stream_generate(
            model, tok, prompt, args.max_tokens, args.temperature, args.top_k, args.rep_penalty, device, use_bf16
        )


if __name__ == "__main__":
    main()