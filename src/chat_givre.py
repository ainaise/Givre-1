import argparse
import contextlib
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from train_givre import CONFIGS, GivreLLM

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"
CKPT_DIR = LAB / "checkpoints"


@torch.no_grad()
def stream_generate(model, tok, prompt, max_new_tokens, temperature, top_k, device, use_bf16):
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
            logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)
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
    parser = argparse.ArgumentParser(description="Interactive prompt tester for Givre-1")
    parser.add_argument("--mode", choices=CONFIGS.keys(), default="36m")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional explicit checkpoint path")
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if args.ckpt:
        ckpt_path = Path(args.ckpt)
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

    cfg = ckpt.get("cfg", CONFIGS[args.mode])
    tok_path = LAB / f"givre_tok_{cfg['vocab_size']}.json"
    if not tok_path.exists():
        print(f"Tokenizer not found: {tok_path}")
        return

    tok = Tokenizer.from_file(str(tok_path))
    model = GivreLLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    val_info = f", val={ckpt['val_loss']:.3f}" if "val_loss" in ckpt else ""
    print(f"Loaded {ckpt_path.name} (step {ckpt.get('step', '?')}{val_info}) | {device} | bf16={use_bf16}")
    print("Note: Givre-1 is a base story-completion model (not instruction-tuned yet).")
    print("Try story openings like: Once upon a time, a little robot")
    print("Type 'quit' to exit.")

    while True:
        try:
            prompt = input("\nPrompt > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit"):
            break
        stream_generate(model, tok, prompt, args.max_tokens, args.temperature, args.top_k, device, use_bf16)


if __name__ == "__main__":
    main()