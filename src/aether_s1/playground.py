"""Streamlit LLM playground for Aether-S1 checkpoints on GPU 0 (bf16)."""

import glob
import json
import os
import re
import threading

import streamlit as st
import torch
from transformers import AutoTokenizer, TextIteratorStreamer

from aether_s1.modelling_utils.modelling_slimL1 import SlimL2ForCausalLM

DEFAULT_RUN_DIR = (
    "/home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/Aether-S1-350M-v2"
)
DEFAULT_TOKENIZER = "/home/soumyodeep/Sandipan/NAS/Tokenizer"
DEFAULT_DEVICE = "cuda:0"
MAX_CONTEXT = 2048

EXAMPLE_PROMPTS = [
    "The Pythagorean theorem states that",
    "Photosynthesis is the process by which",
    "The French Revolution began in 1789 when",
    "In computer science, a binary search tree is",
    "The water cycle describes how",
    "Newton's second law of motion states that",
    "Mitochondria are often called the powerhouse of the cell because",
    "The theory of evolution by natural selection explains",
    "The Great Depression began after the stock market crash of 1929 and",
    "Shakespeare's play Hamlet explores themes of",
]


def _checkpoint_step(path):
    match = re.search(r"checkpoint-(\d+)$", os.path.basename(path))
    return int(match.group(1)) if match else -1


def list_checkpoints(run_dir):
    checkpoints = []
    for path in glob.glob(os.path.join(run_dir, "checkpoint-*")):
        if os.path.isdir(path) and os.path.exists(
            os.path.join(path, "trainer_state.json")
        ):
            checkpoints.append(path)
    return sorted(checkpoints, key=_checkpoint_step)


def resolve_tokenizer_path(checkpoint, fallback):
    for candidate in (checkpoint, os.path.dirname(checkpoint), fallback):
        if not candidate:
            continue
        if os.path.exists(os.path.join(candidate, "tokenizer.json")):
            return candidate
        if os.path.exists(os.path.join(candidate, "tokenizer_config.json")):
            return candidate
    return fallback


def checkpoint_inference_loops(checkpoint, default=2):
    try:
        with open(os.path.join(checkpoint, "config.json")) as handle:
            config = json.load(handle)
        return int(
            (config.get("looped_linear_config") or {}).get(
                "inference_num_loops", default
            )
        )
    except Exception:
        return default


@st.cache_resource(max_entries=1, show_spinner=False)
def load_model(checkpoint, tokenizer_path):
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_tokenizer_path(checkpoint, tokenizer_path), use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = SlimL2ForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=DEFAULT_DEVICE,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tokenizer


def stream_generation(
    model,
    tokenizer,
    prompt,
    *,
    num_loops,
    max_new_tokens,
    temperature,
    top_p,
    top_k,
    repetition_penalty,
    seed,
):
    tokenized = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = tokenized["input_ids"].shape[1]
    available = MAX_CONTEXT - prompt_tokens
    if available <= 0:
        raise ValueError(
            f"prompt is {prompt_tokens} tokens, which exceeds the "
            f"{MAX_CONTEXT}-token context"
        )
    effective_max_new_tokens = min(max_new_tokens, available)

    device = next(model.parameters()).device
    tokenized = {key: value.to(device) for key, value in tokenized.items()}

    do_sample = temperature > 0
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=300.0,
    )

    generate_kwargs = dict(
        **tokenized,
        max_new_tokens=effective_max_new_tokens,
        do_sample=do_sample,
        use_cache=False,
        generation_mode=True,
        num_loops=int(num_loops),
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        repetition_penalty=repetition_penalty,
        streamer=streamer,
    )
    if do_sample:
        generate_kwargs.update(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))

    error = {}

    def run():
        try:
            with torch.inference_mode():
                model.generate(**generate_kwargs)
        except Exception as exc:
            error["exc"] = exc
        finally:
            end = getattr(streamer, "end", None)
            if callable(end):
                try:
                    end()
                except Exception:
                    pass

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    try:
        for chunk in streamer:
            yield chunk
    finally:
        thread.join(timeout=2.0)

    if "exc" in error:
        raise error["exc"]


def main():
    st.set_page_config(page_title="Aether-S1 Playground", layout="wide")

    st.title("Aether-S1 LLM Playground")
    st.caption(
        "Loads a checkpoint in bf16 on GPU 0 with FlashAttention-2. "
        "KV caching is disabled for compatibility, so generation recomputes "
        "the prefix at each step."
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    with st.sidebar:
        st.header("Checkpoint")
        run_dir = st.text_input("Run directory", DEFAULT_RUN_DIR)
        checkpoints = list_checkpoints(run_dir)
        if not checkpoints:
            st.error(f"No checkpoints found under {run_dir}")
            st.stop()

        checkpoint = st.selectbox(
            "Checkpoint",
            checkpoints,
            index=len(checkpoints) - 1,
            format_func=lambda path: os.path.basename(path),
        )
        tokenizer_path = st.text_input("Tokenizer", DEFAULT_TOKENIZER)
        st.caption(
            f"Device: {DEFAULT_DEVICE} | dtype: bfloat16 | "
            "attention: flash_attention_2"
        )
        if st.button("Reload model"):
            load_model.clear()
            st.rerun()

        st.header("Generation")
        default_loops = min(16, max(1, checkpoint_inference_loops(checkpoint)))
        num_loops = st.number_input(
            "Num loops",
            min_value=1,
            max_value=16,
            value=default_loops,
            step=1,
            help=(
                "Override the checkpoint's inference loop count for this "
                "generation. Higher values use more compute."
            ),
        )
        max_new_tokens = st.slider("Max new tokens", 1, 4096, 128)
        st.caption("Output is capped by the model's 2,048-token context.")
        temperature = st.slider(
            "Temperature (0 = greedy)", 0.0, 2.0, 0.7, 0.05
        )
        top_p = st.slider("Top-p", 0.01, 1.0, 0.95, 0.01)
        top_k = st.slider("Top-k (0 = off)", 0, 100, 50)
        repetition_penalty = st.slider(
            "Repetition penalty", 1.0, 2.0, 1.1, 0.01
        )
        seed = st.number_input("Seed", value=42, step=1)

        st.header("Prompt format")
        use_chat_template = st.checkbox("Apply chat template", value=False)
        system_prompt = st.text_area(
            "System prompt",
            "",
            height=80,
            disabled=not use_chat_template,
        )

        st.header("Examples")
        example = st.selectbox(
            "Educational completion prompts",
            EXAMPLE_PROMPTS,
            index=0,
        )
        if st.button("Load example"):
            st.session_state["pending_prompt"] = example
            st.rerun()
        st.caption(
            "Base-model completion prompts (not instruction following)."
        )

        st.header("Session")
        if st.button("Clear chat"):
            st.session_state["messages"] = []
            st.session_state.pop("pending_prompt", None)
            st.rerun()

    with st.spinner("Loading checkpoint (first load can take ~40s)..."):
        try:
            model, tokenizer = load_model(checkpoint, tokenizer_path)
        except Exception as exc:
            st.exception(exc)
            st.stop()

    parameter = next(model.parameters())
    st.success(
        f"Loaded {os.path.basename(checkpoint)} | "
        f"{model.num_parameters():,} params | {parameter.dtype} | {parameter.device}"
    )

    prompt = st.chat_input("Type a message")
    pending_prompt = st.session_state.pop("pending_prompt", None)
    if not prompt:
        prompt = pending_prompt

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt:
        if not prompt.strip():
            st.stop()

        st.session_state["messages"].append(
            {"role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        prompt_text = prompt
        if use_chat_template:
            chat_messages = []
            if system_prompt.strip():
                chat_messages.append(
                    {"role": "system", "content": system_prompt.strip()}
                )
            chat_messages.extend(st.session_state["messages"])
            prompt_text = tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        with st.chat_message("assistant"):
            try:
                output = st.write_stream(
                    stream_generation(
                        model,
                        tokenizer,
                        prompt_text,
                        num_loops=num_loops,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        seed=seed,
                    )
                ) or ""
                st.session_state["messages"].append(
                    {"role": "assistant", "content": output}
                )
            except Exception as exc:
                st.exception(exc)

    st.caption(
        "Aether-S1 SlimLoopedLinearv2 | GPU 0 | bf16 | max context 2048"
    )


if __name__ == "__main__":
    main()
