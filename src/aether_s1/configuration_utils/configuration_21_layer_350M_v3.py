"""21-layer Slim v3 config with a growing loop schedule for ``SlimLoopedLinearv2``.

Compared with the v2 config, the MLA head count is halved (9 query / 9 KV
heads) and the KDA linear-attention heads use ``head_dim=128`` with 9 heads.

``num_loops`` is the base training count. Training stays at 1 loop for the
first ``loops_warmup_steps`` steps, then ramps linearly to ``max_num_loops``
over ``loops_ramp_steps`` steps. ``inference_num_loops`` sets the eval default;
it can still be overridden per call via ``model(..., num_loops=n)``.
"""

from aether_s1.modelling_utils.configuration_slimfm import SlimLinearConfig

# ============================================================
# 21 Layers: 2:1 Slim Delta (KDA) : MLA
# ============================================================

NUM_LAYERS = 21

# MLA: Every third layer
full_attention_layers = list(range(2, NUM_LAYERS, 3))

# KDA: Remaining layers
kda_layers = [
    x for x in range(NUM_LAYERS)
    if x not in full_attention_layers
]

assert len(full_attention_layers) == 7
assert len(kda_layers) == 14
assert len(full_attention_layers) + len(kda_layers) == NUM_LAYERS

PRELUDE_LAYERS = 8
LOOPED_LAYERS = 8
GENERATION_LAYERS = NUM_LAYERS - PRELUDE_LAYERS - LOOPED_LAYERS

assert PRELUDE_LAYERS + LOOPED_LAYERS + GENERATION_LAYERS == NUM_LAYERS


# ============================================================
# Looped Architecture
# ============================================================

values = dict(
    model_type="slim_looped_linear",

    max_positional_embeddings=2048,
    vocab_size=151643,

    hidden_size=1152,
    intermediate_size=3072,

    num_hidden_layers=NUM_LAYERS,

    num_attention_heads=9,
    num_key_value_heads=9,

    attn_res_block_size=None,

    # MLA configuration
    q_lora_rank=512,
    kv_lora_rank=256,

    qk_nope_head_dim=64,
    qk_rope_head_dim=32,
    v_head_dim=64,

    # ========================================================
    # Prelude: Layers 0-7
    # Looped: Layers 8-15
    # Generation: Layers 16-20
    #
    # Growing loop schedule for SlimLoopedLinearv2:
    #   steps 0..30000       -> 1 loop
    #   steps >30000         -> 2 loops
    # ========================================================

    looped_linear_config={
        "prelude_layers": PRELUDE_LAYERS,
        "looped_layers": LOOPED_LAYERS,
        "generation_layers": GENERATION_LAYERS,

        "num_loops": 1,
        "max_num_loops": 2,
        "loops_warmup_steps": 30000,
        "loops_ramp_steps": 1,

        "inference_num_loops": 2,
        "auto_advance_train_step": True,
    },

    # ========================================================
    # KDA / MLA configuration
    # ========================================================

    linear_attn_config={
        "kda_layers": kda_layers,
        "full_attn_layers": full_attention_layers,

        "short_conv_kernel_size": 4,

        "head_dim": 128,
        "num_heads": 9,

        "use_full_gate_rank": True,
    },
)


model_config = SlimLinearConfig(
    **values,
    mla_use_nope=True,
    is_shared_mla=True,
)


# ============================================================
# Print configuration
# ============================================================

print("Total layers:", NUM_LAYERS)
print("KDA layers:", kda_layers)
print("MLA layers:", full_attention_layers)

print("KDA count:", len(kda_layers))
print("MLA count:", len(full_attention_layers))

print("Prelude:", values["looped_linear_config"]["prelude_layers"])
print("Looped:", values["looped_linear_config"]["looped_layers"])
print("Generation:", values["looped_linear_config"]["generation_layers"])

print("Base loops:", values["looped_linear_config"]["num_loops"])
print("Max loops:", values["looped_linear_config"]["max_num_loops"])
print("Loop warmup steps:", values["looped_linear_config"]["loops_warmup_steps"])
print("Loop ramp steps:", values["looped_linear_config"]["loops_ramp_steps"])
print("Inference loops:", values["looped_linear_config"]["inference_num_loops"])

print("MLA attention heads:", values["num_attention_heads"])
print("MLA KV heads:", values["num_key_value_heads"])
print(
    "KDA head_dim:",
    values["linear_attn_config"]["head_dim"],
    "| KDA num_heads:",
    values["linear_attn_config"]["num_heads"],
)
