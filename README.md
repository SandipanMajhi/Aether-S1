# Aether-S1

Looped linear-attention language models with fused Triton kernels. This repo
contains the v2 looped architecture, the pretraining trainer, and the fused
cross-entropy / RMSNorm kernels used during training.

## Highlights

- `SlimLoopedLinearv2`: configurable loop count with a step-based curriculum.
- `SlimL2ForCausalLM`: causal LM using the fused linear cross-entropy
  (`hidden @ Wᵀ` fused with the loss and gradient; no logits tensor in the
  training path, compatible with tied embeddings).
- FlashAttention-2, bf16, fused AdamW, and `torch.compile` by default.
- Streaming pretokenized parquet data.
- 21-layer (~480M with the Qwen2 vocab) and 42-layer (~782M) v2 configs.

## Quick start

Single GPU (GPU 1), 100B-token run with the defaults
(`max_steps=762,940`, batch 2, grad-accum 32, `torch.compile=True`):

```bash
CUDA_VISIBLE_DEVICES=1 python -m aether_s1.pretrain_21layer_350M_v2
```

Two GPUs, 100B-token run:

```bash
torchrun --nproc_per_node=2 -m aether_s1.pretrain_21layer_350M_v2 \
    --max_steps 381470
```

42-layer model:

```bash
python -m aether_s1.pretrain                 # 1 GPU, max_steps=762,940
torchrun --nproc_per_node=2 -m aether_s1.pretrain --max_steps 381470
```

The 42-layer model reaches 6 loops and needs ~35 GiB at batch 2; see
[Benchmarks](#benchmarks) before launching it on a 48 GB card.

Kernel verification suites:

```bash
python -m aether_s1.fused_kernels.fused_crossentropy
python -m aether_s1.fused_kernels.fused_norm
```

## Training progress

![Training loss and grad norm](training_stats.png)

Latest saved checkpoint: **checkpoint-67000** — step 67,000, 8.782B tokens,
Trainer epoch 0.08782 (~8.78% of the planned 100B run). The training process
is further ahead; this plot is from the latest saved checkpoint.

| metric | start | latest | min / max |
|---|---|---|---|
| loss | 12.158 | 3.082 | 3.047 min |
| grad norm | 1.914 | 0.447 | 0.336 min / 3.422 max |
| learning rate | 0 | 3.0e-4 | — |

### Loss, last 5,000 steps

![Loss over the last 5,000 steps](training_loss_last5k.png)

| step | epoch | loss | smoothed |
|---|---|---|---|
| 62,000 | 0.08127 | 3.103 | 3.103 |
| 63,000 | 0.08258 | 3.126 | 3.095 |
| 64,000 | 0.08389 | 3.079 | 3.088 |
| 65,000 | 0.08520 | 3.094 | 3.095 |
| 66,000 | 0.08651 | 3.077 | 3.097 |
| 67,000 | 0.08782 | 3.082 | 3.084 |

Over steps 62,000–67,000 the raw loss fell from **3.103 to 3.082** (−0.021)
and the smoothed loss from **3.103 to 3.084** (−0.019); the minimum was
**3.047**. The loss shows a modest downward drift after the plateau, though it
remains slow and noisy around 3.05–3.13.

The cosine LR is still ~2.95e-4 (half-peak at step ~382k), so the decay is not
yet material. A shorter decay schedule would make the LR drop sooner and may
help break the plateau.

The x-axis is the Trainer `epoch` field. Regenerate both plots from the
latest checkpoint with:

```bash
python scripts/plot_training.py \
    --output training_stats.png \
    --window-output training_loss_last5k.png
```

## Repository layout

```
src/aether_s1/
  configuration_utils/
    configuration_21_layer_350M_v2.py   # 21-layer v2 config (1 -> 2 loops)
    configuration_42_layer_600M_v2.py   # 42-layer v2 config (2 -> 6 loops)
  fused_kernels/
    fused_crossentropy.py               # logits and fused-linear CE + tests
    fused_norm.py                       # RMSNorm fwd/bwd + tests
  modelling_utils/
    modelling_slimL1.py                 # model, v2 loop wrapper, L2 causal LM
    configuration_slimfm.py             # SlimLinearConfig
  trainer.py                            # PretrainArguments + SlimTrainer
  pretrain.py                           # shared pretraining implementation
  pretrain_21layer_350M_v2.py           # 21-layer entrypoint
  playground.py                         # Streamlit LLM playground (GPU 0)
scripts/
  plot_training.py                      # loss/grad-norm plot from checkpoints
training_stats.png                      # latest training plot (embedded above)
training_loss_last5k.png                # last-5k loss zoom (embedded above)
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

| | 21-layer v2 | 42-layer v2 |
|---|---|---|
| Config file | `configuration_21_layer_350M_v2.py` | `configuration_42_layer_600M_v2.py` |
| Layers | 21 | 42 |
| Hidden / intermediate | 1152 / 3072 | 1152 / 3072 |
| Attention heads | 18 | 18 |
| MLA layers | 7 (`2,5,...,20`) | 14 (`2,5,...,41`) |
| KDA layers | 14 | 28 |
| Stage split | 8 prelude / 8 looped / 5 generation | 8 prelude / 16 looped / 18 generation |
| Training loops | **1** for steps 0–30,000, then **2** | 2 for 0–2,000, ramp to 6 over 8,000, then 6 |
| Inference loops | 2 | 6 |
| Parameters (Qwen2 vocab) | **480,393,724** | **782,374,648** |

The “350M/600M” names assume smaller vocabularies; with the Qwen2 vocabulary
the models are ~480M and ~782M parameters.

## Training

### Single GPU (GPU 1), 100B-token run

Defaults: batch 2, grad-accum 32, seq 2048, `max_steps=762,940`, fused AdamW,
bf16, `torch.compile=True`.

```bash
CUDA_VISIBLE_DEVICES=1 python -m aether_s1.pretrain_21layer_350M_v2
```

Output: `/home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/Aether-S1-350M-v2`.

### Two GPUs, 100B-token run

```bash
torchrun --nproc_per_node=2 -m aether_s1.pretrain_21layer_350M_v2 \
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
template. The training run can stay on GPU 1; the playground uses GPU 0.
The main chat keeps a per-session history; **Clear chat** resets it. `Max new
tokens` can be set up to 4096, but output is capped by the 2,048-token context.
When the chat template is off, each turn is generated from the latest message
only; enable it to condition on the full history. Example educational
completion prompts are available in the sidebar; they are base-model
continuations, not instructions.

KV caching is disabled for compatibility with the custom `SlimDynamicCache`,
so generation recomputes the prefix each step; the max context is 2,048 tokens.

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

With the 21-layer loop schedule at 100B on one GPU: 30,000 steps at 1 loop
(3.93B tokens) + 732,940 steps at 2 loops (96.07B tokens).

## Benchmarks

Environment: NVIDIA L40 48 GB, bf16, seq 2048, fused AdamW, real streaming
parquet, `torch.compile=True`, 21-layer model. “Peak” is PyTorch
`max_memory_allocated`; GPU 1 had ~10.5 GiB used by another process during
these runs.

### Launch config (batch 2, grad-accum 32)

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
