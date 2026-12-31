import argparse
import json
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"
DATA_DIR = LAB / "data_124m"

# Verified ungated Hugging Face streaming datasets (45% EN / 35% FR / 20% Python)
DOMAINS = {
    "en": dict(
        repo="HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        col="text",
        train_tokens=315_000_000,
        min_chars=120,
    ),
    "fr": dict(
        repo="HuggingFaceFW/fineweb-2",
        name="fra_Latn",
        col="text",
        train_tokens=245_000_000,
        min_chars=120,
    ),
    "py": dict(
        repo="codeparrot/codeparrot-clean",
        name=None,
        col="content",
        train_tokens=140_000_000,
        min_chars=80,
    ),
}

VOCAB_SIZE = 32000
VAL_RESERVE_DOCS = 6000     # Reserved at the start of each stream (never in tok or train)
VAL_TOKENS = 1_500_000      # Target unseen validation tokens per domain
TOK_DOCS_PER_DOMAIN = 10000 # Balanced sample to train EN/FR/Python BPE tokenizer
TOK_MAX_CHARS = 15_000
MAX_DOC_CHARS = 50_000      # Prevents single giant files from dominating batches
ENCODE_BATCH = 256


def open_stream(spec):
    kwargs = dict(split="train", streaming=True)
    if spec["name"] is not None:
        kwargs["name"] = spec["name"]
    return load_dataset(spec["repo"], **kwargs)


def iter_clean_docs(spec, max_chars=MAX_DOC_CHARS):
    ds = open_stream(spec)
    col = spec["col"]
    min_chars = spec["min_chars"]
    for row in ds:
        text = row.get(col)
        if not isinstance(text, str):
            continue
        if len(text.strip()) < min_chars:
            continue
        yield text[:max_chars]


def build_or_load_tokenizer(tok_path):
    if tok_path.exists():
        print(f"Loading existing tokenizer: {tok_path.name}")
        return Tokenizer.from_file(str(tok_path))

    assert VOCAB_SIZE <= 65535, "vocab_size must fit inside uint16"
    print(f"Collecting balanced EN/FR/Python sample for tokenizer (vocab={VOCAB_SIZE})...")
    samples = []
    for dom, spec in DOMAINS.items():
        t0 = time.time()
        collected = 0
        for good_idx, text in enumerate(iter_clean_docs(spec, max_chars=TOK_MAX_CHARS)):
            if good_idx < VAL_RESERVE_DOCS:
                continue  # Leave leading docs untouched for validation
            samples.append(text)
            collected += 1
            if collected >= TOK_DOCS_PER_DOMAIN:
                break
        print(f"  [{dom}] collected {collected:,} docs in {time.time() - t0:.1f}s")

    print(f"Training ByteLevel BPE tokenizer on {len(samples):,} docs...")
    t0 = time.time()
    tok = Tokenizer(BPE(unk_token="<|pad|>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<|pad|>", "<|bos|>", "<|eos|>"],
    )
    tok.train_from_iterator(samples, trainer=trainer)
    tok.save(str(tok_path))
    print(f"Saved {tok_path.name} in {time.time() - t0:.1f}s")
    return tok


def write_domain_shards(dom, spec, tok, eos_id, scale=1.0):
    val_path = DATA_DIR / f"val_{dom}.bin"
    train_path = DATA_DIR / f"train_{dom}.bin"
    target_val = max(50_000, int(VAL_TOKENS * scale))
    target_train = int(spec["train_tokens"] * scale)

    if val_path.exists() and train_path.exists():
        val_n = val_path.stat().st_size // 2
        train_n = train_path.stat().st_size // 2
        print(f"[{dom}] already done (val={val_n:,}, train={train_n:,} tokens). Skipping.")
        return val_n, train_n

    val_tmp = val_path.with_suffix(".bin.tmp")
    train_tmp = train_path.with_suffix(".bin.tmp")
    val_written = 0
    train_written = 0
    next_log = 10_000_000 if target_train >= 20_000_000 else max(1_000_000, target_train // 4)
    log_step = next_log
    t0 = time.time()

    print(f"\n[{dom}] streaming {spec['repo']} (val target={target_val:,}, train target={target_train:,})")
    train_batch = []

    with open(val_tmp, "wb") as fv, open(train_tmp, "wb") as ft:
        for good_idx, text in enumerate(iter_clean_docs(spec)):
            if good_idx < VAL_RESERVE_DOCS:
                if val_written < target_val:
                    ids = tok.encode(text).ids + [eos_id]
                    np.asarray(ids, dtype=np.uint16).tofile(fv)
                    val_written += len(ids)
                continue

            if good_idx == VAL_RESERVE_DOCS and val_written < target_val:
                print(f"  [{dom}] note: val slice ended at {val_written:,} tokens (< {target_val:,})")

            train_batch.append(text)
            if len(train_batch) >= ENCODE_BATCH:
                chunk = []
                for enc in tok.encode_batch(train_batch):
                    chunk.extend(enc.ids)
                    chunk.append(eos_id)
                train_batch.clear()
                np.asarray(chunk, dtype=np.uint16).tofile(ft)
                train_written += len(chunk)

                if train_written >= next_log:
                    dt = max(time.time() - t0, 1e-6)
                    print(f"  [{dom}] {train_written:>11,} / {target_train:,} tok | {train_written / dt:,.0f} tok/s")
                    next_log += log_step

                if train_written >= target_train:
                    break

        if train_batch and train_written < target_train:
            chunk = []
            for enc in tok.encode_batch(train_batch):
                chunk.extend(enc.ids)
                chunk.append(eos_id)
            np.asarray(chunk, dtype=np.uint16).tofile(ft)
            train_written += len(chunk)

    val_tmp.replace(val_path)
    train_tmp.replace(train_path)
    dt = max(time.time() - t0, 1e-6)
    print(f"[{dom}] DONE in {dt:.1f}s | val={val_written:,} tok | train={train_written:,} tok")
    return val_written, train_written


def main():
    parser = argparse.ArgumentParser(description="Stream & tokenize EN/FR/Python shards for Givre-1-124M")
    parser.add_argument("--scale", type=float, default=1.0, help="Fraction of 700M budget (e.g. 0.5 = 350M tokens)")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = LAB / f"givre_tok_bilingual_{VOCAB_SIZE}.json"
    tok = build_or_load_tokenizer(tok_path)
    eos_id = tok.token_to_id("<|eos|>")

    stats = {}
    for dom, spec in DOMAINS.items():
        val_n, train_n = write_domain_shards(dom, spec, tok, eos_id, scale=args.scale)
        stats[dom] = {"val_tokens": val_n, "train_tokens": train_n}

    meta = {
        "vocab_size": VOCAB_SIZE,
        "eos_id": eos_id,
        "tokenizer": tok_path.name,
        "domains": stats,
        "total_train_tokens": sum(v["train_tokens"] for v in stats.values()),
    }
    meta_path = DATA_DIR / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Quick sanity check comparing old vs new tokenization on French & Python
    print("\n--- Sanity Check (bilingual tokenizer) ---")
    for sample in [
        "Bonjour, comment fonctionne un réseau de neurones aujourd'hui ?",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)",
    ]:
        enc = tok.encode(sample)
        print(f"({len(enc.ids)} tok) {sample.splitlines()[0]} -> {enc.tokens[:10]}")
    print(f"\nAll shards saved to {DATA_DIR} (total train={meta['total_train_tokens']:,} tokens)")


if __name__ == "__main__":
    main()