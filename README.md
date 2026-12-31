# Givre-1 (Milestone 1 — Pipeline & Smoke Test)

Bilingual (EN/FR) decoder-only Transformer trained from scratch on a local workstation (AMD Radeon RX 9070 XT 16 GB, Windows + ROCm PyTorch `2.15.0+rocm10.2.0`).

## Architecture
- RMSNorm, RoPE, SwiGLU, tied embeddings, causal `scaled_dot_product_attention`
- Byte-Level BPE tokenizer (`tokenizers < 1.0`)

## Measured Results (Smoke Tests on TinyStories 20k subset)
| Mode | Params | Best Step | Best Val Loss | Perplexity | Avg Speed | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` | ~1.38M | 600 | 3.657 | 38.76 | 26,068 tok/s | Pipeline sanity check |
| `36m` | ~35.7M | 1500 | 2.038 | 7.67 | 123,791 tok/s | RX 9070 XT smoke test; stopped at step 3000 (overfitting: val rose to 2.566) |

![Givre-1 36M Loss Curve](results/loss_curve_36m.png)

## Key Takeaway
20,000 short stories (~4.1M train tokens) saturate quickly at ~35.7M parameters. Next step: save `best` validation checkpoints separately and scale up training data before moving to the 124M dense base model.