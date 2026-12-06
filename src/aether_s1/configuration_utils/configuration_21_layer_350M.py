from aether_s1.modelling_utils.configuration_slimfm import SlimLinearConfig

full_attention_layers = [2, 5, 8, 11, 14, 17, 20]

kda_layers = [x for x in range(0, 21) if x not in full_attention_layers]


values = dict(
    model_type="slim_looped_linear",
    max_positional_embeddings = 2048,
    vocab_size=151643,
    hidden_size=1152,
    intermediate_size=3072,
    num_hidden_layers=21,
    num_attention_heads=18,
    num_key_value_heads=18,
    attn_res_block_size=None,
    q_lora_rank=512,
    kv_lora_rank=256,
    qk_nope_head_dim=64,
    qk_rope_head_dim=32,
    v_head_dim=64,
    looped_linear_config={
        "prelude_layers": [0, 1, 2, 3, 4, 5, 6, 7],    
        "looped_layers": [8, 9, 10, 11, 12, 13, 14, 15],
        "generation_layers": [15, 16, 17, 18, 19, 20, 21], 
        "num_loops": 2,
    },
    linear_attn_config={
        "kda_layers": kda_layers,
        "full_attn_layers": full_attention_layers,
        "short_conv_kernel_size": 4,
        "head_dim": 64,
        "num_heads": 18,
        "use_full_gate_rank": True,
    },
)

model_config = SlimLinearConfig(**values, 
                                mla_use_nope=True,
                                is_shared_mla=True)