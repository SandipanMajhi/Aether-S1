"""Pretraining entrypoint for the 21-layer 350M Aether-S1 v3 model.

Example:
    torchrun --nproc_per_node=2 -m aether_s1.pretrain_21layer_350M_v3 \
        --output_dir /path/to/run \
        --per_device_train_batch_size 2 \
        --gradient_accumulation_steps 32 \
        --max_steps 100000
"""

from aether_s1.configuration_utils.configuration_21_layer_350M_v3 import (
    model_config,
)
from aether_s1.modelling_utils.modelling_slimL2 import SlimL2ForCausalLM
from aether_s1.pretrain import main

DEFAULT_OUTPUT_DIR = (
    "/home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/Aether-S1-350M-v3"
)


if __name__ == "__main__":
    main(
        base_config=model_config,
        default_output_dir=DEFAULT_OUTPUT_DIR,
        model_cls=SlimL2ForCausalLM,
    )
