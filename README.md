# Givre-1

Bilingual (EN/FR) decoder-only Transformer trained from scratch on a local workstation (AMD Radeon RX 9070 XT 16 GB, Windows + ROCm PyTorch `2.15.0+rocm10.2.0`).

## Architecture
- RMSNorm, RoPE, SwiGLU, tied embeddings, causal `scaled_dot_product_attention`
- Byte-Level BPE tokenizer (`tokenizers < 1.0`, vocab `32,000`)
  - TinyStories runs (`tiny`, `36m`): single-domain English tokenizer
  - `124m`, `moe`, and `sft` runs: bilingual EN/FR/Python tokenizer trained on balanced domain samples
- Stage 4 sparse upcycling (`Givre-1-MoE`): duplicates each dense `124m` SwiGLU FFN into `4` experts with `top-2` routing, renormalized gate weights (exact step-0 equivalence check: `max_logit_diff = 1.34e-05`), and Switch-style load-balancing auxiliary loss (`aux_weight = 0.01`)
- Stage 6 bilingual SFT (`v0.6-sft`): single-turn instruction tuning using `### User:\n...\n### Assistant:\n...<|eos|>` formatting (no vocab resize), prompt-loss masking (`ignore_index=-100`), length-bucketed batching, and token-weighted gradient accumulation

## Measured Results (RX 9070 XT 16 GB)

| Run | Params (Active) | Data | Best Step | Best Val Loss | Perplexity | Avg Speed | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` | ~1.38M | 20k TinyStories | 600 | 3.657 | 38.76 | 26,068 tok/s | Pipeline sanity check |
| `36m` (v0.1) | 35.66M | 20k TinyStories (~4.1M train tok) | 1500 | 2.038 | 7.67 | 123,791 tok/s | Stopped at step 3000 (overfitting: val rose to 2.566) |
| `36m` (v0.2) | 35.66M | 500k TinyStories (98.8M train tok) | 5000 | 1.648 | 5.20 | 125,182 tok/s | ~0.83 epochs, no overfitting |
| `124m` (v0.3) | 123.69M | 700.5M EN/FR/Python shard (655.4M seen) | 20000 | 3.076 | 21.68 | 49,124 tok/s | 20k steps (`bs=4`, `accum=8`, `seq=1024`), ~0.94 epochs |
| `moe` `e4k2` (v0.4) | 321.91M (189.79M) | Upcycled from `124m` + 164M tok (~1.17 total epochs) | 5000 | 3.029 | 20.68 | 22,832 tok/s | `E=4, K=2`, `aux=1.019`, `10.95 GiB` peak VRAM |
| `124m_ctrl` (v0.5) | 123.69M (123.69M) | Continued from `124m` + 164M tok (~1.17 total epochs) | 5000 | 3.041 | 20.92 | 48,874 tok/s | Matched dense control (fresh AdamW, `lr=1e-4→1e-5`) |
| `sft` `moe_e4k2` (v0.6) | 321.91M (189.79M) | 13,060 EN/FR/Python SFT pairs (2 epochs) | 818 | 2.244* | 9.43 | 8,954 tok/s | Prompt-masked CE (`lr=2e-5`, `aux=1.0213`) |

*\*SFT loss is computed only on assistant reply tokens + `<|eos|>` over a separate 543-pair validation split and is not directly comparable to pretraining loss.*

### Domain Breakdown: Dense `124m` Base vs. Upcycled `MoE e4k2`

| Domain | Dataset | Mix | `124m` Val (ppl) | `MoE e4k2` Val (ppl) | Delta |
| :--- | :--- | :--- | :--- | :--- | :--- |
| English | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | 45% | 3.503 (33.22) | 3.453 (31.61) | `-0.050` |
| French | `HuggingFaceFW/fineweb-2` (`fra_Latn`) | 35% | 3.233 (25.36) | 3.185 (24.17) | `-0.048` |
| Python | `codeparrot/codeparrot-clean` | 20% | 1.841 (6.30) | 1.802 (6.06) | `-0.039` |
| **Overall (weighted)** | — | **100%** | **3.076 (21.68)** | **3.029 (20.68)** | **`-0.047`** |

*(The first 6,000 accepted documents per domain were reserved strictly for validation, yielding ~1.5M unseen validation tokens per domain that were never used in tokenizer or model training.)*

### Dense vs. MoE Ablation (+164M Tokens, Matched Schedule)
To separate extra-training gains from sparse MoE capacity, `train_givre_124m_ctrl.py` continued `givre_124m_best.pt` for `5,000` steps with the same fresh AdamW setup, cosine LR (`1e-4 → 1e-5`), data mix, and fixed validation seed (`1337`). *(Batches were freshly sampled rather than replayed token-for-token against the MoE run.)*

| Metric (Step 5,000) | Step 0 Base | Dense `124m` Ctrl | `MoE e4k2` | Pure MoE (`MoE − Ctrl`) |
| :--- | :--- | :--- | :--- | :--- |
| **Overall Val (weighted)** | `3.0763` (`ppl 21.68`) | `3.0408` (`ppl 20.92`) | **`3.0293`** (`ppl 20.68`) | **`-0.0115`** |
| **English (`45%`)** | `3.503` | `3.4675` | `3.4534` | **`-0.0141`** |
| **French (`35%`)** | `3.233` | `3.1990` | `3.1853` | **`-0.0137`** |
| **Python (`20%`)** | `1.841` | `1.8038` | `1.8019` | `-0.0019` |
| **Avg Steady Speed** | — | **`48,874 tok/s`** | `22,832 tok/s` | Dense is **`2.14×` faster** |

- **Gain breakdown:** Out of MoE's `-0.0470` drop below the `124m` base, **`-0.0355` (`75.5%`)** was matched by continuing the dense model, leaving **`-0.0115` (`24.5%`)** as the pure MoE advantage.
- **Early spike cause:** Both runs rose to nearly the exact same peak around step 750 (`3.118` dense vs. `3.119` MoE), showing the temporary bump came from resetting AdamW and warming LR back up to `1e-4` rather than the MoE router.
- **Domain & compute trade-off:** Nearly all of the pure MoE edge landed in natural language (EN `-0.0141`, FR `-0.0137`), while Python essentially tied (`-0.0019`), at a `2.14×` wall-clock speed cost.

![Dense vs MoE Ablation](results/ablation_moe_vs_dense.png)

### MoE Routing Observations (`E=4, K=2`)
- **No router collapse:** auxiliary load-balancing loss stayed at `1.019` (ideal floor = `1.0`).
- **Dip-and-recovery:** validation loss briefly rose from `3.076` (step 0) to `3.119` (step 750) while AdamW/LR reset and the new router adapted, passed the dense baseline at step 2,500 (`3.075`), and improved on every eval through step 5,000 (`3.029`).
- **Mild domain specialization:** max per-`(layer, expert)` EN/FR/PY routing gap moved from `12.77%` (random init at step 0) to `4.89%` (step 5,000). Top skewed slots:
  - `L12 E2`: `gap=4.89%` (`en=27.7%`, `fr=24.9%`, `py=22.8%`)
  - `L00 E1`: `gap=4.85%` (`en=15.7%`, `fr=14.3%`, `py=19.1%`)
  - `L13 E2`: `gap=4.50%` (`en=21.7%`, `fr=25.2%`, `py=26.2%`)

### Bilingual Instruction Tuning (`v0.6-sft`)
Fine-tuned from `givre_moe_e4k2_best.pt` on single-turn pairs from `OpenAssistant/oasst1`, `OpenAssistant/oasst2` (FR), `jpacifico/French-Alpaca-dataset-Instruct-110K`, `tatsu-lab/alpaca`, and `sahil2801/CodeAlpaca-20k` (Python-prioritized), plus 60 EN/FR greeting/identity seed rows. Filtered `136` train rows and `6` val rows containing UTF-8/Latin-1 mojibake (leaving `13,060` train rows — `6,368` EN, `3,791` FR, `2,841` PY, `60` seed — and `543` val rows — `200` EN, `194` FR, `149` PY).

| Split | Step 0 (`*INIT*`) | Step 818 (`*BEST*`) | Delta | Final ppl |
| :--- | :--- | :--- | :--- | :--- |
| **Overall** | `2.5651` (`ppl 13.00`) | **`2.2440`** | `-0.3211` | `9.43` |
| **EN** | `2.7836` | `2.5673` | `-0.2163` | `13.03` |
| **FR** | `2.4837` | `2.1411` | `-0.3426` | `8.51` |
| **Python** | `2.0218` | `1.4096` | **`-0.6122`** | `4.09` |
| **Aux Loss** | `1.0703` | `1.0213` | `-0.0490` | — |

#### Honest Sample Outputs (`givre_sft_moe_e4k2_best.pt`)
*Default (`temp=0.7, rep_penalty=1.1`):*
- **`hi`** → `The answer to this question is [Hardly, I am a teacher!]` *(clean `<|eos|>` stop, off-topic)*
- **`who are you?`** → `I am a business person and I am interested in applying for financial aid, finance, and education.` *(hallucinated persona — seed rows were only 0.46% of training data)*
- **`bonjour`** → `Pour un entretien entre les différents responsables du monde médical, la question est de savoir si le patient doit être en mesure d'identifier une pathologie médicale.` *(fluent mojibake-free French, off-topic)*
- **`explique brièvement ce qu'est un ordinateur`** → On-topic, grammatical French paragraph stopping cleanly on `<|eos|>`, with repetitive/fuzzy factual phrasing.
- **`write a python function to reverse a string.`** → Valid signature and docstring, ending in `return ''.join(reverse_string(s))` *(infinite recursion bug)*.

*Low-temp (`temp=0.2, rep_penalty=1.0`):*
- **`write a python function to reverse a string.`** → Entered a repetition loop (`if string[i] == string[i+1:] and string[i+1] == string[i+1:]...`).
- **`write a python function to add two numbers.`** → `def add_numbers(num): return num * num` *(valid syntax, wrong signature and logic)*.

**Takeaway:** SFT reliably taught turn structure, language matching, clean `<|eos|>` stopping, mojibake-free French, and Python formatting, while exposing two clear limits: (1) greeting/identity seeds were diluted at `0.46%` of the mix, and (2) ~819M pretraining tokens is far below what reliable code logic or factual Q&A require.

![Givre-1 MoE SFT Loss Curve](results/loss_curve_sft_moe_e4k2.png)

![Givre-1 MoE Loss Curve](results/loss_curve_moe_e4k2.png)

![Givre-1 MoE Routing Heatmap](results/moe_routing_e4k2.png)

![Givre-1 124M Loss Curve](results/loss_curve_124m.png)

![Givre-1 36M Loss Curve](results/loss_curve_36m.png)

## Scripts (`src/`)
- `prepare_data_124m.py` — streams and tokenizes leak-free EN/FR/Python `uint16` shards + balanced bilingual tokenizer
- `train_givre.py` — core dense model definition (`RMSNorm`, `RoPE`, `SwiGLU`) and TinyStories training (`tiny` / `36m`)
- `train_givre_124m.py` — disk-streamed `np.memmap` trainer with per-domain eval, atomic checkpointing, and `--bench` mode
- `train_givre_124m_ctrl.py` — matched dense `124m` continuation control for MoE ablation
- `train_givre_moe.py` — sparse upcycling (`GivreMoE`), exact step-0 equivalence verification, load-balancing loss, and per-layer domain routing logger
- `prepare_sft.py` — builds bilingual EN/FR + Python SFT splits with greeting seeds and `<|eos|>` termination
- `train_sft.py` — prompt-masked, length-bucketed SFT trainer supporting dense and MoE checkpoints
- `chat_givre.py` — interactive tester supporting base completion and auto-detected SFT chat templates (`--rep-penalty`, `--temperature`, `--raw`)
- `plot_metrics.py` / `plot_124m.py` / `plot_moe.py` / `plot_ablation.py` / `plot_sft.py` — loss curves, MoE routing heatmap, and dense-vs-MoE ablation plotter

## Roadmap
- `v0.1-milestone1` — `tiny` + `36m` 20k overfitting curve
- `v0.2-36m-500k` — `36m` scaled to 500k TinyStories (`val=1.648`, `ppl=5.20`)
- `v0.3-124m-base` — dense `123.69M` bilingual EN/FR + Python base model (`val=3.076`, `ppl=21.68`)
- `v0.4-moe-e4k2` — sparse-upcycled `321.91M` (`189.79M` active) MoE model (`val=3.029`, `ppl=20.68`) with routing heatmap
- `v0.5-ablation` — matched dense `124m` continuation control (`val=3.0408` vs. `3.0293`, isolating `24.5%` pure MoE edge)
- `v0.6-sft` — bilingual instruction-tuned MoE checkpoint (`val=2.2440`, `ppl=9.43`) with honest EN/FR/Python eval samples
- Next candidates: heavier greeting/identity SFT v2 pass, or streaming fresh data for longer pretraining