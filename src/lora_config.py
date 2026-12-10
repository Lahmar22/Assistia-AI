from peft import LoraConfig, TaskType

def configure_lora():
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "v_proj"
        ],

        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    return lora_config

    # print(lora_config)

# configure_lora()