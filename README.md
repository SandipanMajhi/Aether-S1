# Aether-S1

Looped linear-attention language models with fused Triton kernels. The repo
contains the v2 and v3 looped architectures, the pretraining trainer, the
Streamlit playground, and the fused cross-entropy / RMSNorm kernels used during
training.

## Highlights

- `SlimLoopedLinearv2`: configurable loop count with a step-based curriculum.
- `SlimL2ForCausalLM`: causal LM using the fused linear cross-entropy
  (`hidden @ Wᵀ` fused with the loss and gradient; no logits tensor in the
  training path, compatible with tied embeddings).
- **v3 (`modelling_slimL2.py`)**: per-layer **gated residual** across loops
  (previous loop state transformed by `gated_residual`, added to the current
  loop layer output), 9 MLA heads, and KDA `head_dim=128` with 9 heads.
- FlashAttention-2, bf16, fused AdamW, and `torch.compile` by default.
- Streaming pretokenized parquet data.
- 21-layer v2/v3 (~480M with the Qwen2 vocab) and 42-layer v2 (~782M) configs.

## Quick start

### v2 (21 layers, 18 heads) — GPU 1

```bash
CUDA_VISIBLE_DEVICES=1 python -m aether_s1.pretrain_21layer_350M_v2
```

Output: `/home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/Aether-S1-350M-v2`.

### v3 (21 layers, 9 MLA heads, KDA head_dim 128) — GPU 0

```bash
CUDA_VISIBLE_DEVICES=0 python -m aether_s1.pretrain_21layer_350M_v3
```

Output: `/home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/Aether-S1-350M-v3`.

### Two GPUs, 100B-token run

```bash
torchrun --nproc_per_node=2 -m aether_s1.pretrain_21layer_350M_v2 \
    --max_steps 381470
torchrun --nproc_per_node=2 -m aether_s1.pretrain_21layer_350M_v3 \
    --max_steps 381470
```

### 42-layer model

```bash
python -m aether_s1.pretrain                 # 1 GPU, max_steps=762,940
torchrun --nproc_per_node=2 -m aether_s1.pretrain --max_steps 381470
```

The 42-layer model reaches 6 loops and needs ~35 GiB at batch 2; see
[Benchmarks](#benchmarks) before launching it on a 48 GB card.

### Kernel verification suites

```bash
python -m aether_s1.fused_kernels.fused_crossentropy
python -m aether_s1.fused_kernels.fused_norm
```

## Training progress

### v2 — checkpoint-96000

![v2 training loss and grad norm](training_stats_v2.png)

Latest saved checkpoint: **checkpoint-96000** — step 96,000, 12.583B tokens,
Trainer epoch 0.12583 (~12.58% of the planned 100B run). Training is at
~step 96,125.

| metric | start | latest | min / max |
|---|---|---|---|
| loss | 12.158 | 3.040 | 2.989 min |
| grad norm | 1.914 | 0.486 | 0.336 min / 3.422 max |
| learning rate | 0 | 2.888e-4 | — |

**Last 5,000 steps (91,000 → 96,000):**

![v2 loss last 5k](training_loss_last5k_v2.png)

| step | epoch | loss | smoothed |
|---|---|---|---|
| 91,000 | 0.11927 | 3.046 | 3.046 |
| 92,000 | 0.12059 | 3.049 | 3.045 |
| 93,000 | 0.12190 | 3.050 | 3.053 |
| 94,000 | 0.12321 | 3.035 | 3.038 |
| 95,000 | 0.12452 | 3.011 | 3.027 |
| 96,000 | 0.12583 | 3.040 | 3.047 |

Over steps 91,000–96,000 the raw loss moved from **3.046 to 3.040** (−0.005)
and the smoothed loss from **3.046 to 3.047** (+0.001); the minimum was
**2.989**. v2 is essentially plateaued around **3.0–3.05** at this point.
The cosine LR is 2.888e-4 (half-peak at ~382k), so decay is still slow.

### v3 — checkpoint-34000

![v3 training loss and grad norm](training_stats_v3.png)

Latest saved checkpoint: **checkpoint-34000** — step 34,000, 4.456B tokens,
Trainer epoch 0.04456 (~4.46% of the planned 100B run). Training is at
~step 34,737. v3 is still early in the 2-loop phase (which starts at step
30,000 and activates the gated residual).

| metric | start | latest | min / max |
|---|---|---|---|
| loss | 12.179 | 3.187 | 3.149 min |
| grad norm | 1.516 | 0.535 | 0.356 min / 9.938 max |
| learning rate | 0 | 2.987e-4 | — |

**Last 5,000 steps (29,000 → 34,000):**

![v3 loss last 5k](training_loss_last5k_v3.png)

| step | epoch | loss | smoothed |
|---|---|---|---|
| 29,000 | 0.03801 | 3.220 | 3.220 |
| 30,000 | 0.03932 | 3.221 | 3.208 |
| 31,000 | 0.04063 | 3.184 | 3.203 |
| 32,000 | 0.04194 | 3.197 | 3.194 |
| 33,000 | 0.04325 | 3.200 | 3.186 |
| 34,000 | 0.04456 | 3.187 | 3.187 |

Over steps 29,000–34,000 the raw loss fell from **3.220 to 3.187** (−0.033)
and the smoothed loss from **3.220 to 3.187** (−0.033); the minimum was
**3.149**. The 1→2 loop transition at step 30,000 (with gated residual) did
not produce a sharp loss jump. There is a gradient spike at step 33,070
(`grad_norm=9.94`, loss 3.37); loss recovered after it.

### Last 5,000 steps: v2 vs v3

![v2 vs v3 last 5k loss](training_loss_last5k_compare.png)

| run | window | loss (start → end) | smoothed (start → end) | min |
|---|---|---|---|---|
| v2 | 91k → 96k | 3.046 → 3.040 (−0.005) | 3.046 → 3.047 | 2.989 |
| v3 | 29k → 34k | 3.220 → 3.187 (−0.033) | 3.220 → 3.187 | 3.149 |

v2 is at 96k steps / 12.583B tokens and plateaued near 3.0; v3 is at 34k
steps / 4.456B tokens and still trending down. They are at very different
training budgets, so the absolute losses are not directly comparable.

Regenerate the per-run plots:

```bash
python scripts/plot_training.py \
    --run-dir /home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/Aether-S1-350M-v2 \
    --output training_stats_v2.png \
    --window-output training_loss_last5k_v2.png

python scripts/plot_training.py \
    --run-dir /home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/Aether-S1-350M-v3 \
    --output training_stats_v3.png \
    --window-output training_loss_last5k_v3.png
```

The x-axis is the Trainer `epoch` field.

## Repository layout

```
src/aether_s1/
  configuration_utils/
    configuration_21_layer_350M_v2.py   # 21-layer v2 config (18 heads, 1 -> 2 loops)
    configuration_21_layer_350M_v3.py   # 21-layer v3 config (9 heads, KDA dim 128, 1 -> 2 loops)
    configuration_42_layer_600M_v2.py   # 42-layer v2 config (2 -> 6 loops)
  fused_kernels/
    fused_crossentropy.py               # logits and fused-linear CE + tests
    fused_norm.py                       # RMSNorm fwd/bwd + tests
  modelling_utils/
    modelling_slimL1.py                 # v2 model, loop wrapper, L2 causal LM
    modelling_slimL2.py                 # v3 model with per-layer gated residual
    configuration_slimfm.py             # SlimLinearConfig
  trainer.py                            # PretrainArguments + SlimTrainer
  pretrain.py                           # shared pretraining implementation
  pretrain_21layer_350M_v2.py           # v2 entrypoint
  pretrain_21layer_350M_v3.py           # v3 entrypoint (imports modelling_slimL2)
  playground.py                         # Streamlit LLM playground (GPU 0)
scripts/
  plot_training.py                      # loss/grad-norm plot from checkpoints
training_stats_v2.png                   # v2 full training plot
training_stats_v3.png                   # v3 full training plot
training_loss_last5k_v2.png             # v2 last-5k loss zoom
training_loss_last5k_v3.png             # v3 last-5k loss zoom
training_loss_last5k_compare.png        # v2 vs v3 last-5k comparison
```

## Installation

Python 3.13, CUDA, `torch==2.8`, `transformers>=5.26`, `flash-attn`,
`flash-linear-attention`, `accelerate`, `datasets`, `matplotlib`, `streamlit`,
and `triton`.

```bash
uv sync
# or
pip install -e .
```

`accelerate` is required by the Hugging Face `Trainer`; `bitsandbytes` is only
needed for `--optim adamw_bnb_8bit`.

## Data and tokenizer

- Tokenizer: `/home/soumyodeep/Sandipan/NAS/Tokenizer` (Qwen2, 151,665 tokens,
  `pad_token_id = eos_token_id = 151,643`).
- Pretokenized data:
  `/home/soumyodeep/Sandipan/NAS/Pretraining_data/fineweb-edu/tokenized_2048`
  — 4,931 parquet shards, each row is 2,048 tokens with an `n_tokens` count.
  A 20-shard sample gives mean `n_tokens = 2,047.88`, i.e. padding is
  negligible; the dataset is ~50.2M sequences ≈ **102.8B tokens**.

The pretraining scripts override the config's `vocab_size` with
`len(tokenizer)` and mask padded labels with `-100`; `pad_token_id` is cleared
on the embedding so the EOS/pad token (which also appears in content) remains
trainable.

## Model configurations

| | 21-layer v2 | 21-layer v3 | 42-layer v2 |
|---|---|---|---|
| Config file | `configuration_21_layer_350M_v2.py` | `configuration_21_layer_350M_v3.py` | `configuration_42_layer_600M_v2.py` |
| Model code | `modelling_slimL1.py` | `modelling_slimL2.py` | `modelling_slimL1.py` |
| Layers | 21 | 21 | 42 |
| Hidden / intermediate | 1152 / 3072 | 1152 / 3072 | 1152 / 3072 |
| MLA heads (Q / KV) | 18 / 18 | **9 / 9** | 18 / 18 |
| KDA head_dim / heads | 64 / 18 | **128 / 9** | 64 / 18 |
| MLA dims (q_lora/kv_lora/nope/rope/v) | 512 / 256 / 64 / 32 / 64 | 512 / 256 / 64 / 32 / 64 | 512 / 256 / 64 / 32 / 64 |
| MLA layers | 7 (`2,5,...,20`) | 7 (`2,5,...,20`) | 14 (`2,5,...,41`) |
| KDA layers | 14 | 14 | 28 |
| Stage split | 8 prelude / 8 looped / 5 generation | 8 prelude / 8 looped / 5 generation | 8 prelude / 16 looped / 18 generation |
| Training loops | **1** for steps 0–30,000, then **2** | **1** for steps 0–30,000, then **2** | 2 for 0–2,000, ramp to 6 over 8,000, then 6 |
| Inference loops | 2 | 2 | 6 |
| Loop residual | none | **per-layer gated residual from loop 2** | none |
| Parameters (Qwen2 vocab) | **480,393,724** | **482,979,326** | **782,374,648** |

The “350M/600M” names assume smaller vocabularies; with the Qwen2 vocabulary
the models are ~480M (v2/v3) and ~782M (42-layer).

### v3 gated residual

`modelling_slimL2.py` adds `gate_norm` and `gated_residual`:

```python
def gated_residual(self, x):
    x = self.gate_norm(x)
    gate = F.silu(x)
    return x * gate
```

In the looped block, each looped layer records its output per layer index.
From the second loop onward, after a layer runs, its current output is combined
with the previous loop's state for that layer:

```python
hidden_states = hidden_states + self.gated_residual(previous_loop_states[idx])
```

The norm is inside `gated_residual`; no extra norm is applied to the sum.
With `num_loops=1` the behavior is unchanged; the gated residual activates
from loop 2. v3 uses KDA `head_dim=128`, KDA `num_heads=9` (branch split
`9 // 2 = 4`), and MLA 9 query / 9 KV heads. `SlimL2ForCausalLM` in
`modelling_slimL2.py` instantiates `SlimLoopedLinearv2`.

## Training

### v2 single GPU (GPU 1)

```bash
CUDA_VISIBLE_DEVICES=1 python -m aether_s1.pretrain_21layer_350M_v2
```

### v3 single GPU (GPU 0)

```bash
CUDA_VISIBLE_DEVICES=0 python -m aether_s1.pretrain_21layer_350M_v3
```

### Two GPUs, 100B-token run

```bash
torchrun --nproc_per_node=2 -m aether_s1.pretrain_21layer_350M_v2 \
    --max_steps 381470
torchrun --nproc_per_node=2 -m aether_s1.pretrain_21layer_350M_v3 \
    --max_steps 381470
```

### 42-layer model

```bash
python -m aether_s1.pretrain                 # 1 GPU, max_steps=762,940
torchrun --nproc_per_node=2 -m aether_s1.pretrain --max_steps 381470
```

### Common overrides

```bash
--per_device_train_batch_size 2
--gradient_accumulation_steps 32
--learning_rate 3e-4
--max_steps 762940
--output_dir /path/to/run
--no_torch_compile
--optim adamw_bnb_8bit          # 8-bit states; default is adamw_torch_fused
--resume_from_checkpoint /path/to/checkpoint
```

## Playground (GPU 0)

The Streamlit playground loads a checkpoint in bf16 on `cuda:0` with
FlashAttention-2 and streams generations:

```bash
CUDA_VISIBLE_DEVICES=0 streamlit run src/aether_s1/playground.py \
    --server.address 0.0.0.0 --server.port 8501
```

Open `http://<host>:8501`. The sidebar selects the run directory/checkpoint,
tokenizer, number of loop iterations, sampling parameters, and optional chat
template. The main chat keeps a per-session history; **Clear chat** resets it.
`Max new tokens` can be set up to 4096, but output is capped by the 2,048-token
context. When the chat template is off, each turn is generated from the latest
message only; enable it to condition on the full history. Example educational
completion prompts are available in the sidebar; they are base-model
continuations, not instructions.

KV caching is disabled for compatibility with the custom `SlimDynamicCache`,
so generation recomputes the prefix each step; the max context is 2,048 tokens.

**v3 playground note:** `playground.py` currently imports `SlimL2ForCausalLM`
from `modelling_slimL1.py`, so it is compatible with **v2** checkpoints. The v3
checkpoints require the `modelling_slimL2.py` model class (with `gate_norm` and
gated residual); switch the import to `modelling_slimL2` before selecting the
`Aether-S1-350M-v3` run directory.

## Hyperparameters (defaults)

| Parameter | Value |
|---|---|
| per-device train batch | 2 |
| gradient accumulation | 32 |
| sequence length | 2048 |
| learning rate | 3e-4 |
| weight decay | 0.1 |
| warmup steps | 2,000 |
| LR schedule | cosine |
| max grad norm | 1.0 |
| precision | bf16 (TF32 enabled) |
| optimizer | `adamw_torch_fused` |
| torch.compile | `True` (`"default"` mode) |
| dataloader workers | 4 |
| logging / save steps | 10 / 1,000 |
| save total limit | 3 |
| seed | 42 |
| attention | `flash_attention_2` |

## Token budget

`tokens/optimizer step = per_device_batch × grad_accum × world_size × 2048`.

| GPUs | tokens/step | 100k steps | steps for 100B | steps for ~102.8B |
|---|---|---|---|---|
| 1 | 131,072 | 13.11B | **762,940** | 784,302 |
| 2 | 262,144 | 26.21B | **381,470** | 392,151 |

With the 21-layer v2/v3 loop schedule at 100B on one GPU: 30,000 steps at
1 loop (3.93B tokens) + 732,940 steps at 2 loops (96.07B tokens).

## Benchmarks

Environment: NVIDIA L40 48 GB, bf16, seq 2048, fused AdamW, real streaming
parquet, `torch.compile=True`, 21-layer model. “Peak” is PyTorch
`max_memory_allocated`; GPU 1 had ~10.5 GiB used by another process during
these runs.

### v2 launch config (batch 2, grad-accum 32)

| loops | peak alloc | peak reserved | first step (compile) | steady step | throughput |
|---|---|---|---|---|---|
| 1 | **12.74 GiB** | 12.96 GiB | 44.4 s | ~7.6 s | ~17.2k tok/s |
| 2 | **14.43 GiB** | 14.63 GiB | 30.6 s | ~9.4 s | ~13.9k tok/s |

- 50-step 1-loop run: 422 s total, 6,553,600 tokens.
- 10-step 2-loop run: 120.8 s total, 1,310,720 tokens.
- GPU 1 free memory during tests: ~34.6 GiB; the worst-case 2-loop peak
  (~14.4 GiB) leaves ~19 GiB headroom.
- Transitioning from 1 to 2 loops at step 30,000 triggers a one-time compile
  (~30 s) and moves to the ~9.4 s/step regime.

### v3 observed

- 482,979,326 parameters; 9 MLA heads (9 KV heads); KDA `head_dim=128`,
  `num_heads=9`.
- Running on GPU 0: training process uses **~14.4 GiB** (observed at ~34.7k
  steps in the 2-loop phase); steady step time **~9.3 s/step**; gated residual
  active from loop 2.
- GPU 0 also hosts other processes (~17.7 GiB at the time of measurement), so
  confirm free VRAM before launching.

### 21-layer scaling (first-step peak, before compile tuning)

| per-device batch | 1 loop | 4 loops |
|---|---|---|
| 1 | 5.25 GiB | 8.74 GiB |
| 2 | 8.93 GiB | 15.92 GiB |
| 4 | 16.31 GiB | 30.28 GiB |

Steady-state peaks are higher by ~1.8 GiB once optimizer states exist; the
launch-config table above is the authoritative compiled/real-data result.

### 42-layer reference

- 782.4M parameters.
- Batch 1, 6 loops: 20.54 GiB peak.
- Batch 2, 2 loops: 20.33 GiB peak.
- Batch 2, 6 loops / batch 4, 2 loops: OOM at ~33.2 GiB with the other GPU 1
  process present (~35 GiB needed on an empty card).
- Batch 4, 6 loops: ~60–65 GiB (estimated) — not feasible on a 48 GB L40.

### Optimizer memory

| optimizer | state tensors (480M model) | effect on peak |
|---|---|---|
| fused AdamW (bf16 states) | ~1.79 GiB | baseline |
| `adamw_bnb_8bit` | ~1.48 GiB | steady-state only; peak unchanged (activation-bound) |

### Rough wall-clock for 100B

- 1 GPU: 30,000 × 7.6 s + 732,940 × 9.4 s ≈ **82 days**.
- 2 GPUs: ~half the steps at the same per-step time → **~41 days**.

These are estimates; `torch.compile` and data-dependent recompiles can shift
them.

## Fused kernels

Run the self-contained verification suites:

```bash
python -m aether_s1.fused_kernels.fused_crossentropy
python -m aether_s1.fused_kernels.fused_norm
```

Measured kernel results (bf16):

- RMSNorm (N=16384, H=1152): fused forward 0.061 ms vs 0.673 ms
  (`SlimRMSNorm` math) / 0.870 ms (native `rms_norm`); fwd+bwd 0.428 ms vs
  3.07 / 3.62 ms.
- Cross-entropy (2048 × 151643): fused forward 0.89 ms vs 2.32 ms PyTorch;
  fwd+bwd 3.66 ms vs 7.13 ms.
- Fused linear CE: fwd+bwd ~93.9 ms vs 92.4 ms for `matmul + CE`, but 1.32×
  lower peak memory (4.03 vs 5.32 GiB) and bit-identical gradients.

## Notes and limitations

- `SlimL2ForCausalLM` returns `logits=None` while training (the fused linear
  CE does not materialize logits). Call with `labels=None` for inference logits.
- v3 uses `modelling_slimL2.SlimL2ForCausalLM` with `SlimLoopedLinearv2`;
  v2 uses the L1 implementation. The v3 gated residual is applied per looped
  layer from loop 2 onward and is inactive at `num_loops=1`.
- `torch.compile` makes the first step slow; changing loop counts recompiles.
  `torch._dynamo.config.suppress_errors=True` and a higher cache limit are set
  in the entrypoints.
- Cached generation with transformers 5.26 needs additional `SlimDynamicCache`
  methods (`get_query_offset`, int-compatible `get_mask_sizes`); pretraining
  uses `use_cache=False` and is unaffected.
- The spike transform is enabled and operates per head (`SlimRMSNorm(head_dim)`
  on the spike branch).
- `activation_checkpointing` defaults to `False`; the custom `_run_layer` does
  not currently implement checkpointing.
- The default `max_steps=762,940` assumes one GPU, batch 2, grad-accum 32, and
  seq 2048. Recompute for other setups:
  `ceil(total_tokens / (batch × grad_accum × world_size × seq_len))`.
