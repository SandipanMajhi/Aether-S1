"""Pretraining trainer and hyperparameters for Aether-S1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from transformers import Trainer, TrainingArguments


@dataclass
class PretrainArguments:
    tokenizer_path: str = "/home/soumyodeep/Sandipan/NAS/Tokenizer"
    data_path: str = (
        "/home/soumyodeep/Sandipan/NAS/Pretraining_data/fineweb-edu/tokenized_2048"
    )
    output_dir: str = (
        "/home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/Aether-S1-600M-v2"
    )

    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 2000
    lr_scheduler_type: str = "cosine"
    max_steps: int = 762_940
    max_grad_norm: float = 1.0

    logging_steps: int = 10
    save_steps: int = 1000
    save_total_limit: int = 3
    dataloader_num_workers: int = 4

    bf16: bool = True
    tf32: bool = True
    optim: str = "adamw_torch_fused"
    torch_compile: bool = True
    gradient_checkpointing: bool = False

    shuffle_buffer_size: int = 10_000
    seed: int = 42
    report_to: str = "none"
    resume_from_checkpoint: Optional[str] = None


def build_training_arguments(args: PretrainArguments) -> TrainingArguments:
    return TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        max_steps=args.max_steps,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        logging_strategy="steps",
        logging_first_step=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="no",
        bf16=args.bf16,
        fp16=False,
        tf32=args.tf32,
        optim=args.optim,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        prediction_loss_only=True,
        activation_checkpointing=args.gradient_checkpointing,
        torch_compile=args.torch_compile,
        torch_compile_mode="default",
        average_tokens_across_devices=True,
        ddp_find_unused_parameters=True,
        include_num_input_tokens_seen=True,
        accelerator_config={"dispatch_batches": True, "split_batches": False},
        report_to=args.report_to,
        seed=args.seed,
        data_seed=args.seed,
    )


def _unwrap_model(model):
    while True:
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
            continue
        if hasattr(model, "module"):
            model = model.module
            continue
        return model


class SlimTrainer(Trainer):
    """Trainer that drives the ``SlimLoopedLinearv2`` loop schedule.

    The model's ``num_loops`` is computed from the optimizer step and passed
    explicitly, so the schedule is based on real optimizer steps rather than
    forward calls (and gradient-checkpoint recomputation cannot advance it).
    """

    def training_step(self, model, inputs, num_items_in_batch=None):
        inner = _unwrap_model(model)
        base_model = getattr(inner, "model", None)
        if base_model is not None and hasattr(base_model, "num_loops_for_step"):
            inputs = dict(inputs)
            inputs["num_loops"] = int(
                base_model.num_loops_for_step(self.state.global_step)
            )
        return super().training_step(
            model, inputs, num_items_in_batch=num_items_in_batch
        )
