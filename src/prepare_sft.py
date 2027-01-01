import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "private_lab"
DATA_DIR = LAB / "data_124m"
SFT_DIR = LAB / "data_sft"

USER_TAG = "### User:\n"
ASST_TAG = "\n### Assistant:\n"
MOJIBAKE_RE = re.compile(r"(?:\u00c3|\u00e2\u20ac|\u00c2)|\ufffd")

DEFAULT_FR_CANDIDATES = [
    "jpacifico/French-Alpaca-dataset-Instruct-110K",
]

GREETING_SEEDS = [
    # English (30)
    ("en", "hi", "Hi! How can I help you today?"),
    ("en", "hi!", "Hi there! What would you like to ask or work on?"),
    ("en", "hello", "Hello! What can I help you with today?"),
    ("en", "hello!", "Hello! How can I help you?"),
    ("en", "hey", "Hey! What would you like to talk about or work on?"),
    ("en", "hey there", "Hey! How can I help you today?"),
    ("en", "good morning", "Good morning! What can I help you with today?"),
    ("en", "good afternoon", "Good afternoon! How can I assist you?"),
    ("en", "good evening", "Good evening! What can I help you with?"),
    ("en", "howdy", "Hello! What can I help you with today?"),
    ("en", "yo", "Hey! What do you need help with?"),
    ("en", "what's up?", "Not much, since I am an AI model. What would you like to work on?"),
    ("en", "how are you?", "I am an AI language model, so I do not have feelings, but I am ready to help! What can I do for you?"),
    ("en", "how's it going?", "Everything is running smoothly on my end. How can I help you today?"),
    ("en", "nice to meet you", "Nice to meet you too! What would you like to try?"),
    ("en", "can you help me?", "Yes, I will do my best to help with English, French, or basic Python questions. What do you need?"),
    ("en", "help", "I can chat in English or French and attempt basic Python examples. Ask me a question to get started!"),
    ("en", "who are you?", "I am Givre-1, a small bilingual English and French language model trained from scratch on a local GPU."),
    ("en", "what is your name?", "My name is Givre-1. I am a compact bilingual language model trained on English, French, and Python."),
    ("en", "what are you?", "I am Givre-1, a small Mixture-of-Experts Transformer trained from scratch for English, French, and Python."),
    ("en", "tell me about yourself", "I am Givre-1, a bilingual (EN/FR) experimental language model trained from scratch on a local workstation."),
    ("en", "who made you?", "I was trained from scratch as an independent local AI project called Givre-1."),
    ("en", "are you human?", "No, I am an AI language model called Givre-1, not a human."),
    ("en", "what languages do you speak?", "I was pretrained primarily on English, French, and Python code."),
    ("en", "what can you do?", "I can respond to simple prompts in English and French and generate basic Python snippets, though my knowledge is limited because I am a small model."),
    ("en", "can you help me with python?", "Yes, I can try to help with basic Python questions and examples. What are you working on?"),
    ("en", "thanks", "You're welcome! Let me know if you need anything else."),
    ("en", "thank you", "You're welcome! Feel free to ask another question."),
    ("en", "bye", "Goodbye! Have a great day."),
    ("en", "goodbye", "Goodbye! See you next time."),
    # French (30)
    ("fr", "bonjour", "Bonjour ! Comment puis-je vous aider aujourd'hui ?"),
    ("fr", "bonjour !", "Bonjour ! Sur quoi puis-je t'aider aujourd'hui ?"),
    ("fr", "salut", "Salut ! De quoi veux-tu parler ou sur quoi puis-je t'aider ?"),
    ("fr", "salut !", "Salut ! Comment puis-je t'aider ?"),
    ("fr", "coucou", "Coucou ! Comment puis-je t'aider ?"),
    ("fr", "bonsoir", "Bonsoir ! En quoi puis-je vous être utile ?"),
    ("fr", "allô", "Bonjour ! Comment puis-je vous aider ?"),
    ("fr", "bon matin", "Bon matin ! En quoi puis-je t'aider aujourd'hui ?"),
    ("fr", "ça va ?", "Je suis un modèle de langage, donc je n'ai pas de sentiments, mais je suis prêt à t'aider ! Que veux-tu faire ?"),
    ("fr", "comment vas-tu ?", "Tout fonctionne bien de mon côté ! Comment puis-je vous aider ?"),
    ("fr", "comment allez-vous ?", "Je suis un programme informatique, mais je suis prêt à vous répondre. De quoi avez-vous besoin ?"),
    ("fr", "tu vas bien ?", "Tout tourne bien ! Sur quoi veux-tu qu'on travaille ?"),
    ("fr", "enchanté", "Enchanté ! N'hésite pas à me poser une question en français, en anglais ou en Python."),
    ("fr", "peux-tu m'aider ?", "Oui, je vais essayer de t'aider avec des questions simples en français, en anglais ou en Python. Que cherches-tu ?"),
    ("fr", "aide", "Je peux répondre à des messages simples en français et en anglais et proposer des exemples basiques en Python. Pose-moi une question !"),
    ("fr", "qui es-tu ?", "Je suis Givre-1, un petit modèle de langage bilingue français et anglais entraîné depuis zéro sur un GPU local."),
    ("fr", "comment t'appelles-tu ?", "Je m'appelle Givre-1. Je suis un petit modèle bilingue entraîné sur le français, l'anglais et Python."),
    ("fr", "quel est ton nom ?", "Mon nom est Givre-1, un modèle expérimental bilingue entraîné en local."),
    ("fr", "qu'est-ce que tu es ?", "Je suis Givre-1, un petit modèle Transformer Mixture-of-Experts entraîné depuis zéro."),
    ("fr", "qui t'a créé ?", "J'ai été entraîné depuis zéro dans le cadre du projet local expérimental Givre-1."),
    ("fr", "présente-toi", "Je suis Givre-1, un petit modèle de langage expérimental bilingue (français/anglais) entraîné sur un poste local."),
    ("fr", "es-tu humain ?", "Non, je suis un modèle d'intelligence artificielle appelé Givre-1, pas un humain."),
    ("fr", "quelles langues parles-tu ?", "J'ai été pré-entraîné principalement sur l'anglais, le français et le code Python."),
    ("fr", "que peux-tu faire ?", "Je peux répondre à des questions simples en français et en anglais et tenter des exemples basiques en Python, avec des connaissances limitées."),
    ("fr", "peux-tu m'aider en python ?", "Oui, je peux essayer d'aider avec des exemples et questions simples en Python. Que veux-tu faire ?"),
    ("fr", "merci", "Avec plaisir ! N'hésite pas si tu as d'autres questions."),
    ("fr", "merci beaucoup", "De rien ! Fais-moi signe si tu as besoin d'autre chose."),
    ("fr", "au revoir", "Au revoir ! Passe une excellente journée."),
    ("fr", "à bientôt", "À bientôt ! Bonne continuation."),
    ("fr", "bonne journée", "Merci, bonne journée à toi aussi !"),
]


def format_prompt(user_text):
    return f"{USER_TAG}{user_text.strip()}{ASST_TAG}"


def load_oasst_pairs(repo_id, max_en, max_fr, rng):
    print(f"Loading {repo_id}...")
    en_pairs, fr_pairs = [], []
    try:
        roots = {}
        replies = {}
        for split_name in ("train", "validation"):
            try:
                ds = load_dataset(repo_id, split=split_name)
            except Exception:
                continue
            for row in ds:
                if row.get("deleted") is True or row.get("review_result") is False:
                    continue
                lang = row.get("lang")
                if lang not in ("en", "fr"):
                    continue
                if lang == "en" and max_en <= 0:
                    continue
                if lang == "fr" and max_fr <= 0:
                    continue
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                parent_id = row.get("parent_id")
                role = row.get("role")
                msg_id = row.get("message_id")
                if parent_id is None and role == "prompter" and msg_id:
                    roots[msg_id] = (lang, text)
                elif parent_id is not None and role == "assistant":
                    rank = row.get("rank")
                    rank_val = float(rank) if isinstance(rank, (int, float)) else 999.0
                    cur = replies.get(parent_id)
                    if cur is None or rank_val < cur[0]:
                        replies[parent_id] = (rank_val, text)

        src_tag = repo_id.split("/")[-1].lower()
        for msg_id, (lang, prompt) in roots.items():
            best = replies.get(msg_id)
            if best is None:
                continue
            _, reply = best
            if len(prompt) < 2 or len(reply) < 4:
                continue
            item = {"source": src_tag, "domain": lang, "user": prompt, "assistant": reply}
            if lang == "en":
                en_pairs.append(item)
            else:
                fr_pairs.append(item)

        rng.shuffle(en_pairs)
        rng.shuffle(fr_pairs)
        en_pairs = en_pairs[:max(0, max_en)]
        fr_pairs = fr_pairs[:max(0, max_fr)]
        print(f"  {src_tag} extracted: en={len(en_pairs):,}, fr={len(fr_pairs):,}")
    except Exception as exc:
        print(f"  [WARN] Could not load {repo_id}: {exc}")
    return en_pairs, fr_pairs


def extract_generic_pair(row):
    inst = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    out = (row.get("output") or row.get("response") or "").strip()
    if inst and out:
        return (f"{inst}\n\n{inp}" if inp else inst), out

    prompt = (row.get("prompt") or "").strip()
    reply = (row.get("response") or row.get("completion") or row.get("answer") or "").strip()
    if prompt and reply:
        return prompt, reply

    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list) and len(msgs) >= 2:
        m0, m1 = msgs[0], msgs[1]
        if isinstance(m0, dict) and isinstance(m1, dict):
            r0 = str(m0.get("role") or m0.get("from") or "").lower()
            r1 = str(m1.get("role") or m1.get("from") or "").lower()
            c0 = str(m0.get("content") or m0.get("value") or "").strip()
            c1 = str(m1.get("content") or m1.get("value") or "").strip()
            if r0 in ("user", "human", "prompter") and r1 in ("assistant", "gpt", "bot") and c0 and c1:
                return c0, c1

    return None, None


def load_extra_fr_pairs(fr_repos, need_fr, rng):
    if need_fr <= 0:
        return []
    collected = []
    for repo_id in fr_repos:
        if len(collected) >= need_fr:
            break
        print(f"Loading French candidate {repo_id}...")
        try:
            ds = load_dataset(repo_id, split="train")
            rows = []
            src_tag = repo_id.split("/")[-1].lower()
            for row in ds:
                u, a = extract_generic_pair(row)
                if u and a and len(u) >= 2 and len(a) >= 4:
                    rows.append({"source": src_tag, "domain": "fr", "user": u, "assistant": a})
            rng.shuffle(rows)
            take = rows[: max(0, need_fr - len(collected))]
            collected.extend(take)
            print(f"  {src_tag} extracted: {len(take):,} (available={len(rows):,})")
        except Exception as exc:
            print(f"  [WARN] Could not load {repo_id}: {exc}")
    return collected


def load_alpaca_pairs(repo_id, domain, source_name, max_items, prefer_python, rng):
    if max_items <= 0:
        return []
    print(f"Loading {repo_id}...")
    items = []
    try:
        ds = load_dataset(repo_id, split="train")
        py_rows, other_rows = [], []
        py_keywords = ("python", "def ", "list", "dict", "pandas", "numpy", "pytest", "import ", "tuple")
        for row in ds:
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if not inst or not out or len(out) < 4:
                continue
            prompt = f"{inst}\n\n{inp}" if inp else inst
            entry = {"source": source_name, "domain": domain, "user": prompt, "assistant": out}
            if prefer_python:
                blob = f"{inst} {inp} {out}".lower()
                if any(k in blob for k in py_keywords):
                    py_rows.append(entry)
                else:
                    other_rows.append(entry)
            else:
                other_rows.append(entry)

        rng.shuffle(py_rows)
        rng.shuffle(other_rows)
        items = (py_rows + other_rows)[:max_items] if prefer_python else other_rows[:max_items]
        print(f"  {source_name} extracted: {len(items):,}" + (f" (python-matched={len(py_rows):,})" if prefer_python else ""))
    except Exception as exc:
        print(f"  [WARN] Could not load {repo_id}: {exc}")
    return items


def tokenize_and_filter(items, tok, eos_id, max_seq_len):
    kept = []
    dropped_len = 0
    seen_prompts = set()
    for it in items:
        key = (it["domain"], it["user"].strip().lower())
        if it["source"] != "seed" and key in seen_prompts:
            continue
        seen_prompts.add(key)

        prompt_ids = tok.encode(format_prompt(it["user"])).ids
        resp_ids = tok.encode(it["assistant"].strip()).ids + [eos_id]
        if len(prompt_ids) < 2 or len(resp_ids) < 3:
            continue
        if len(prompt_ids) + len(resp_ids) > max_seq_len:
            dropped_len += 1
            continue
        kept.append({
            "source": it["source"],
            "domain": it["domain"],
            "user": it["user"].strip(),
            "assistant": it["assistant"].strip(),
            "prompt_ids": prompt_ids,
            "resp_ids": resp_ids,
        })
    return kept, dropped_len


def main():
    parser = argparse.ArgumentParser(description="Build bilingual EN/FR + Python SFT dataset for Givre-1")
    parser.add_argument("--max-oasst-en", type=int, default=6000)
    parser.add_argument("--target-fr", type=int, default=4500, help="Target total FR pairs across sources")
    parser.add_argument("--max-alpaca", type=int, default=3000)
    parser.add_argument("--max-code", type=int, default=3000)
    parser.add_argument("--fr-repo", action="append", default=None, help="Optional extra French HF dataset repo(s)")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--greeting-repeats", type=int, default=9, help="60 seed pairs x 9 = 540 rows (~4% of mix)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    meta_path = DATA_DIR / "meta.json"
    if meta_path.exists():
        tok_name = json.loads(meta_path.read_text(encoding="utf-8"))["tokenizer"]
    else:
        tok_name = "givre_tok_bilingual_32000.json"

    tok_path = LAB / tok_name
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tok_path}")
    tok = Tokenizer.from_file(str(tok_path))
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    if eos_id is None or pad_id is None:
        raise ValueError(f"Tokenizer {tok_name} is missing <|eos|> or <|pad|> special tokens.")

    print(f"Using tokenizer: {tok_name} (pad_id={pad_id}, eos_id={eos_id})")
    oasst_en, oasst_fr = load_oasst_pairs("OpenAssistant/oasst1", args.max_oasst_en, args.target_fr, rng)
    _, oasst2_fr = load_oasst_pairs("OpenAssistant/oasst2", 0, max(0, args.target_fr - len(oasst_fr)), rng)

    fr_all = oasst_fr + oasst2_fr
    fr_repos = args.fr_repo if args.fr_repo else DEFAULT_FR_CANDIDATES
    need_fr = max(0, args.target_fr - len(fr_all))
    extra_fr = load_extra_fr_pairs(fr_repos, need_fr, rng)
    fr_all.extend(extra_fr)

    alpaca_en = load_alpaca_pairs("tatsu-lab/alpaca", "en", "alpaca", args.max_alpaca, False, rng)
    code_py = load_alpaca_pairs("sahil2801/CodeAlpaca-20k", "py", "code_alpaca", args.max_code, True, rng)

    seeds = []
    for _ in range(max(1, args.greeting_repeats)):
        for dom, u, a in GREETING_SEEDS:
            seeds.append({"source": "seed", "domain": dom, "user": u, "assistant": a})

    raw_all = oasst_en + fr_all + alpaca_en + code_py
    if not raw_all:
        raise RuntimeError("No external datasets loaded. Check your internet connection or dataset IDs.")

    tokenized_ext, dropped_len = tokenize_and_filter(raw_all, tok, eos_id, args.max_seq_len)
    tokenized_seeds, _ = tokenize_and_filter(seeds, tok, eos_id, args.max_seq_len)

    # Stratified train/val split (greeting seeds go strictly to train)
    by_dom = {"en": [], "fr": [], "py": []}
    for ex in tokenized_ext:
        by_dom.setdefault(ex["domain"], []).append(ex)

    train_items, val_items = [], []
    for dom, items in by_dom.items():
        rng.shuffle(items)
        if not items:
            continue
        n_val = min(200, max(10, int(0.05 * len(items)))) if len(items) >= 40 else max(1, len(items) // 5)
        val_items.extend(items[:n_val])
        train_items.extend(items[n_val:])

    train_items.extend(tokenized_seeds)
    rng.shuffle(train_items)
    rng.shuffle(val_items)

    # Built-in mojibake filter (matches v0.6-sft val split exactly when applied post-split)
    before_tr, before_va = len(train_items), len(val_items)
    train_items = [r for r in train_items if not MOJIBAKE_RE.search(r["user"] + "\n" + r["assistant"])]
    val_items = [r for r in val_items if not MOJIBAKE_RE.search(r["user"] + "\n" + r["assistant"])]
    dropped_moji_tr = before_tr - len(train_items)
    dropped_moji_va = before_va - len(val_items)

    tr_dom = Counter(r["domain"] for r in train_items if r["source"] != "seed")
    va_dom = Counter(r["domain"] for r in val_items if r["source"] != "seed")
    dom_counts = {d: {"train": tr_dom.get(d, 0), "val": va_dom.get(d, 0)} for d in ("en", "fr", "py")}
    seed_in_train = sum(1 for r in train_items if r["source"] == "seed")
    seed_pct = 100.0 * seed_in_train / max(1, len(train_items))

    SFT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SFT_DIR / "train.jsonl", "w", encoding="utf-8") as f:
        for ex in train_items:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(SFT_DIR / "val.jsonl", "w", encoding="utf-8") as f:
        for ex in val_items:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    meta = {
        "tokenizer": tok_name,
        "user_tag": USER_TAG,
        "asst_tag": ASST_TAG,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "max_seq_len": args.max_seq_len,
        "train_total": len(train_items),
        "val_total": len(val_items),
        "seed_unique_pairs": len(GREETING_SEEDS),
        "seed_repeats": max(1, args.greeting_repeats),
        "seed_rows_in_train": seed_in_train,
        "seed_share_pct": round(seed_pct, 2),
        "dropped_too_long": dropped_len,
        "dropped_mojibake": {"train": dropped_moji_tr, "val": dropped_moji_va},
        "domains_excl_seed": dom_counts,
    }
    (SFT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n--- SFT Dataset Summary ---")
    print(f"Train total      : {len(train_items):,} (includes {seed_in_train} greeting/identity rows = {seed_pct:.2f}%)")
    print(f"Val total        : {len(val_items):,}")
    print(f"Dropped >{args.max_seq_len} tok: {dropped_len:,}")
    print(f"Dropped mojibake : train={dropped_moji_tr}, val={dropped_moji_va}")
    for dom, c in dom_counts.items():
        print(f"  [{dom}] train={c['train']:,} | val={c['val']:,}")

    sample = next((ex for ex in train_items if ex["domain"] == "fr" and ex["source"] != "seed"), train_items[0])
    decoded_prompt = tok.decode(sample["prompt_ids"], skip_special_tokens=False)
    decoded_resp = tok.decode(sample["resp_ids"], skip_special_tokens=False)
    ends_eos = sample["resp_ids"][-1] == eos_id
    print(f"\n--- Sample Roundtrip ({sample['source']} / {sample['domain']}, ends_with_eos={ends_eos}) ---")
    print(f"PROMPT ({len(sample['prompt_ids'])} tok, masked):\n{decoded_prompt!r}")
    print(f"REPLY  ({len(sample['resp_ids'])} tok, trained):\n{decoded_resp!r}")
    print(f"\nSaved -> {SFT_DIR}")


if __name__ == "__main__":
    main()