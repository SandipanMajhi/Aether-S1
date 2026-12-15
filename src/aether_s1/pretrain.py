"""Pretraining entrypoint for the 42-layer Aether-S1 v2 model.

Example:
    torchrun --nproc_per_node=2 -m aether_s1.pretrain \
        --output_dir /path/to/run \
        --per_device_train_batch_size 2 \
        --gradient_accumulation_steps 32 \
        --max_steps 100000
"""

from __future__ import annotations

import copy
import glob
import os
from dataclasses import dataclass

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, HfArgumentParser

from aether_s1.modelling_utils.modelling_slimL1 import SlimL2ForCausalLM
from aether_s1.trainer import (
    PretrainArguments,
    SlimTrainer,
    build_training_arguments,
)


@dataclass
class CausalLMCollator:
    pad_token_id: int
    ignore_index: int = -100

    def __call__(self, features):
        max_len = max(len(feature["input_ids"]) for feature in features)
        batch_size = len(features)

        input_ids = torch.full(
            (batch_size, max_len), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for row, feature in enumerate(features):
            ids = feature["input_ids"]
            n_tokens = int(feature.get("n_tokens", len(ids)))
            n_tokens = max(0, min(n_tokens, len(ids), max_len))
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, :n_tokens] = 1

        labels = input_ids.clone()
        labels[attention_mask == 0] = self.ignore_index

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def build_tokenizer(tokenizer_path):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def prepare_config(tokenizer, base_config=None):
    """Copy the v2 config and reconcile it with the pretokenized data.

    ``vocab_size`` follows the tokenizer (the data uses the Qwen2 vocabulary),
    and ``pad_token_id`` is cleared because the padding token is also the EOS
    token that appears inside real documents; freezing that embedding row would
    prevent EOS from being learned. Padding is masked through ``labels=-100``
    and ``attention_mask`` instead. ``use_cache`` is disabled for training.
    """
    if base_config is None:
        from aether_s1.configuration_utils.configuration_42_layer_600M_v2 import (
            model_config as base_model_config,
        )
        base_config = base_model_config
    config = copy.deepcopy(base_config)

    config.vocab_size = len(tokenizer)
    config.eos_token_id = tokenizer.eos_token_id
    if tokenizer.bos_token_id is not None:
        config.bos_token_id = tokenizer.bos_token_id
    config.pad_token_id = None
    config.tie_word_embeddings = True
    config.use_cache = False
    config.dtype = torch.bfloat16
    config._attn_implementation = "flash_attention_2"

    loop_cfg = dict(config.looped_linear_config or {})
    loop_cfg["auto_advance_train_step"] = False
    config.looped_linear_config = loop_cfg
    return config


def build_model(config, model_cls=None):
    if model_cls is None:
        model_cls = SlimL2ForCausalLM
    model = model_cls(config)
    model = model.to(dtype=torch.bfloat16)
    model.config.use_cache = False

    assert model.config._attn_implementation == "flash_attention_2"
    assert model.lm_head.weight is model.model.embed_tokens.weight
    return model


def load_train_dataset(data_path, shuffle_buffer_size, seed):
    files = sorted(glob.glob(os.path.join(data_path, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files found under {data_path}")

    dataset = load_dataset(
        "parquet", data_files=files, split="train", streaming=True
    )
    if shuffle_buffer_size and shuffle_buffer_size > 0:
        dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer_size)
    return dataset, files


def main(base_config=None, default_output_dir=None, model_cls=None):
    parser = HfArgumentParser(PretrainArguments)
    (args,) = parser.parse_args_into_dataclasses()

    if default_output_dir and args.output_dir == PretrainArguments().output_dir:
        args.output_dir = default_output_dir

    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.cache_size_limit = 128
    torch.set_float32_matmul_precision("high")
    if args.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = build_tokenizer(args.tokenizer_path)
    config = prepare_config(tokenizer, base_config)
    model = build_model(config, model_cls)
    dataset, files = load_train_dataset(
        args.data_path, args.shuffle_buffer_size, args.seed
    )
    collator = CausalLMCollator(pad_token_id=tokenizer.pad_token_id)
    training_args = build_training_arguments(args)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    effective_batch = (
        args.per_device_train_batch_size
        * args.gradient_accumulation_steps
        * world_size
    )
    seq_len = config.max_positional_embeddings

    print("=" * 70)
    print(f"tokenizer           : {args.tokenizer_path}")
    print(f"data                : {args.data_path} ({len(files)} parquet files)")
    print(f"output              : {args.output_dir}")
    print(f"vocab_size          : {config.vocab_size}")
    print(f"parameters          : {model.num_parameters():,}")
    print(f"attn_implementation : {config._attn_implementation}")
    print(f"torch_compile       : {args.torch_compile}")
    print(f"seq_len             : {seq_len}")
    print(f"world_size          : {world_size}")
    print(
        f"effective batch     : {effective_batch} sequences "
        f"({effective_batch * seq_len:,} tokens/step)"
    )
    print(f"max_steps           : {args.max_steps}")
    print("=" * 70)

    trainer = SlimTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(args.output_dir)
    trainer.save_state()
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
