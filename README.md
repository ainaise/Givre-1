# Givre-1

Bilingual (EN/FR) decoder-only Transformer trained from scratch on a local workstation (AMD Radeon RX 9070 XT 16 GB, Windows + ROCm PyTorch `2.15.0+rocm10.2.0`).

## Architecture
- RMSNorm, RoPE, SwiGLU, tied embeddings, causal `scaled_dot_product_attention`
- Byte-Level BPE tokenizer (`tokenizers < 1.0`, vocab `32,000`)
  - TinyStories runs (`tiny`, `36m`): single-domain English tokenizer
  - `124m`, `moe`, and `sft` runs: bilingual EN/FR/Python tokenizer trained on balanced domain samples
- Stage 4 sparse upcycling (`Givre-1-MoE`): duplicates each dense `124m` SwiGLU FFN into `4` experts with `top-2` routing, renormalized gate weights (exact step-0 equivalence check: `max_logit_diff = 1.34e-05`), and Switch-style load-balancing auxiliary loss (`aux_weight = 0.01`)
- Stage 6 bilingual SFT (`v0.6-sft` / `v0.7-sft-v2`): single-turn instruction tuning using `### User:\n...\n### Assistant:\n...<|eos|>` formatting (no vocab resize), prompt-loss masking (`ignore_index=-100`), length-bucketed batching, and token-weighted gradient accumulation

## Quick Start
```powershell
# 1. Create venv, install your GPU PyTorch build (ROCm/CUDA), then:
pip install -r requirements.txt

# 2. Pretrain dense 124M + upcycle to MoE E=4 K=2 (plus optional dense control)
python src\prepare_data_124m.py
python src\train_givre_124m.py
python src\train_givre_moe.py
python src\train_givre_124m_ctrl.py

# 3. Build mojibake-filtered SFT data and fine-tune (SFT v2)
python src\prepare_sft.py
python src\train_sft.py --run-tag v2

# 4. Chat interactively or generate plots
python src\chat_givre.py --ckpt private_lab\checkpoints\givre_sft_moe_e4k2_v2_best.pt
python src\plot_sft.py --run-tag v2