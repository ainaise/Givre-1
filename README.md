# Givre-1

Bilingual (EN/FR) decoder-only Transformer trained from scratch on a local workstation (AMD Radeon RX 9070 XT 16 GB, Windows + ROCm PyTorch `2.15.0+rocm10.2.0`).

## Architecture
- RMSNorm, RoPE, SwiGLU, tied embeddings, causal `scaled_dot_product_attention`
- Byte-Level BPE tokenizer (`tokenizers < 1.0`, vocab `32,000`)
  - TinyStories runs (`tiny`, `36m`): single-domain English tokenizer
  - `124m` base run: bilingual EN/FR/Python tokenizer trained on balanced domain samples

## Measured Results (RX 9070 XT 16 GB)

| Run | Params | Data | Best Step | Best Val Loss | Perplexity | Avg Speed | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` | ~1.38M | 20k TinyStories | 600 | 3.657 | 38.76 | 26,068 tok/s | Pipeline sanity check |
| `36m` (v0.1) | 35.66M | 20k TinyStories (~4.1M train tok) | 1500 | 2.038 | 7.67 | 123,791 tok/s | Stopped at step 3000 (overfitting: val rose to 2.566) |
| `36m` (v0.2) | 35.66M | 500k TinyStories (98.8M train tok) | 5000 | 1.648 | 5.20 | 125,182 tok/s | ~0.83 epochs, no overfitting |
| `124m` (v0.3) | 123.69M | 700.5M EN/FR/Python shard (655.4M seen) | 20000 | 3.076 | 21.68 | 49,124 tok/s | 20k steps (`bs=4`, `accum=8`, `seq=1024`), ~0.94 epochs, no overfitting |

### Givre-1-124M Domain Breakdown (Step 20,000)

| Domain | Dataset | Mix | Train Shard | Val Loss | Perplexity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| English | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | 45% | 315.1M tok | 3.503 | 33.22 |
| French | `HuggingFaceFW/fineweb-2` (`fra_Latn`) | 35% | 245.1M tok | 3.233 | 25.36 |
| Python | `codeparrot/codeparrot-clean` | 20% | 140.2M tok | 1.841 | 6.30 |
| **Overall (weighted)** | — | **100%** | **700.5M tok** | **3.076** | **21.68** |

*(The first 6,000 accepted documents per domain were reserved strictly for validation, yielding ~1.5M unseen validation tokens per domain that were never used in tokenizer or model training.)*

![Givre-1 124M Loss Curve](results/loss_curve_124m.png)

![Givre-1 36M Loss Curve](results/loss_curve_36m.png)

## Scripts (`src/`)
- `prepare_data_124m.py` — streams and tokenizes leak-free EN/FR/Python `uint16` shards + balanced bilingual tokenizer
- `train_givre.py` — core model definition (`RMSNorm`, `RoPE`, `SwiGLU`) and TinyStories training (`tiny` / `36m`)
- `train_givre_124m.py` — disk-streamed `np.memmap` trainer with per-domain eval, atomic checkpointing, and `--bench` mode
- `chat_givre.py` — interactive completion tester (auto-loads checkpoint tokenizer, adds `--rep-penalty`)
- `plot_metrics.py` / `plot_124m.py` — loss curve plotting utilities

## Roadmap
- `v0.1-milestone1` — `tiny` + `36m` 20k overfitting curve
- `v0.2-36m-500k` — `36m` scaled to 500k TinyStories (`val=1.648`, `ppl=5.20`)
- `v0.3-124m-base` — dense `123.69M` bilingual EN/FR + Python base model (`val=3.076`, `ppl=21.68`)
- Next: **Stage 4** — sparse upcycling of `124m` into `Givre-1-MoE` and measuring expert specialization across EN, FR, and Python