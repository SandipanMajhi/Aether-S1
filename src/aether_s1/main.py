from aether_s1 import SlimLinearConfig, SlimL1ForCausalLM
from aether_s1.configuration_utils.configuration_21_layer_350M import model_config
from transformers import AutoModelForCausalLM, AutoConfig

TOKENIZER_PATH = "/home/soumyodeep/OpenLLMs/Aether-S1/src/aether_s1/Tokenizer"
OUTPUT_PATH = "/home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/"


def inspect_model(model):

    print("\n" + "=" * 100)
    print("MODEL ARCHITECTURE")
    print("=" * 100)

    print(model)

    # --------------------------------------------------
    # 1. Model-level statistics
    # --------------------------------------------------

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("\n" + "=" * 100)
    print("MODEL STATISTICS")
    print("=" * 100)

    print(f"Total parameters       : {total_params:,}")
    print(f"Trainable parameters   : {trainable_params:,}")
    print(f"Non-trainable params   : {total_params - trainable_params:,}")
    print(f"Model dtype            : {model.dtype}")
    print(f"Model device           : {model.device}")

    # --------------------------------------------------
    # 2. Every module / layer
    # --------------------------------------------------

    print("\n" + "=" * 100)
    print("ALL MODULES")
    print("=" * 100)

    for name, module in model.named_modules(remove_duplicate=False):

        module_params = sum(p.numel() for p in module.parameters(recurse=False))

        print(
            f"{name:<75} "
            f"{module.__class__.__name__:<30} "
            f"Params: {module_params:>15,}"
        )

    # --------------------------------------------------
    # 3. Every individual parameter
    # --------------------------------------------------

    print("\n" + "=" * 100)
    print("ALL PARAMETERS")
    print("=" * 100)

    for name, param in model.named_parameters(remove_duplicate=False):

        print(
            f"{name:<85} "
            f"Shape: {str(tuple(param.shape)):<30} "
            f"Params: {param.numel():>15,} "
            f"Trainable: {param.requires_grad}"
        )

    # --------------------------------------------------
    # 4. Parameters grouped by top-level layer
    # --------------------------------------------------

    print("\n" + "=" * 100)
    print("PARAMETERS GROUPED BY TOP-LEVEL MODULE")
    print("=" * 100)

    module_stats = {}

    for name, param in model.named_parameters():

        module_name = name.split(".")[0]

        if module_name not in module_stats:
            module_stats[module_name] = {
                "params": 0,
                "tensors": 0
            }

        module_stats[module_name]["params"] += param.numel()
        module_stats[module_name]["tensors"] += 1

    for name, stats in module_stats.items():

        print(
            f"{name:<50} "
            f"Tensors: {stats['tensors']:>5} "
            f"Parameters: {stats['params']:>15,}"
        )


if __name__ == "__main__":
    AutoConfig.register("slim_looped_linear", SlimLinearConfig)
    AutoModelForCausalLM.register(SlimLinearConfig, SlimL1ForCausalLM)

    model = AutoModelForCausalLM.from_config(config = model_config, 
                                             dtype = "bfloat16",
                                             attn_implementation = "flash_attention_2")

    model = model.to("cuda")

    print(model)
    print(f"Parameters: {model.num_parameters():,}")
    print(f"Model dtype: {model.dtype}")
    print(f"Model device: {model.device}")

    inspect_model(model)





    
