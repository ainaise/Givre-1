# Givre-1

Bilingual (EN/FR) decoder-only Transformer trained from scratch on a local workstation (AMD Radeon RX 9070 XT 16 GB, Windows + ROCm PyTorch `2.15.0+rocm10.2.0`).

## Architecture
- RMSNorm, RoPE, SwiGLU, tied embeddings, causal `scaled_dot_product_attention`
- Byte-Level BPE tokenizer (`tokenizers < 1.0`)

## Measured Results (TinyStories — RX 9070 XT 16 GB)
| Run | Params | Data | Best Step | Best Val Loss | Perplexity | Avg Speed | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` | ~1.38M | 20k stories | 600 | 3.657 | 38.76 | 26,068 tok/s | Pipeline sanity check |
| `36m` (v0.1) | 35.66M | 20k stories (~4.1M train tok) | 1500 | 2.038 | 7.67 | 123,791 tok/s | Stopped at step 3000 (overfitting: val rose to 2.566) |
| `36m` (v0.2) | 35.66M | 500k stories (98.8M train tok) | 5000 | 1.648 | 5.20 | 125,182 tok/s | ~0.83 epochs, no overfitting, separate best checkpoint |

![Givre-1 36M Loss Curve](results/loss_curve_36m.png)

## Key Takeaway
Scaling the training set 25× eliminated memorization and dropped validation perplexity from `7.67` to `5.20` on the same 35.66M architecture. (The original 20k overfitting curve is archived under tag `v0.1-milestone1`.) Next step: transition to Stage 3 (`124M` dense base model) with streaming bilingual EN/FR and Python data.