
from aether_s1.modelling_utils.configuration_slimfm import SlimLinearConfig

# ============================================================
# 40 Layers: 2:1 Slim Delta (KDA) : MLA
# ============================================================

NUM_LAYERS = 42

# MLA: Every third layer
full_attention_layers = list(range(2, NUM_LAYERS, 3))

# KDA: Remaining layers
kda_layers = [
    x for x in range(NUM_LAYERS)
    if x not in full_attention_layers
]

assert len(full_attention_layers) == 14
assert len(kda_layers) == 28
assert len(full_attention_layers) + len(kda_layers) == NUM_LAYERS


# ============================================================
# Looped Architecture
# ============================================================

values = dict(
    model_type="slim_looped_linear",

    max_positional_embeddings=2048,
    vocab_size=32000,

    hidden_size=1152,
    intermediate_size=3072,

    num_hidden_layers=NUM_LAYERS,

    num_attention_heads=18,
    num_key_value_heads=18,

    attn_res_block_size=None,

    # MLA configuration
    q_lora_rank=512,
    kv_lora_rank=256,

    qk_nope_head_dim=64,
    qk_rope_head_dim=32,
    v_head_dim=64,

    # ========================================================
    # Prelude: Layers 0-7
    # Looped: Layers 8-23
    # Generation: Layers 24-39
    # ========================================================

    looped_linear_config={
        "prelude_layers": 8,
        "looped_layers": 16,
        "generation_layers": 16,
        "num_loops": 2,
    },

    # ========================================================
    # KDA / MLA configuration
    # ========================================================

    linear_attn_config={
        "kda_layers": kda_layers,
        "full_attn_layers": full_attention_layers,

        "short_conv_kernel_size": 4,

        "head_dim": 64,
        "num_heads": 18,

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

print("Number of loops:", values["looped_linear_config"]["num_loops"])
