import torch
from peft import prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from trl import SFTConfig
from model_settings import MODEL_NAME


def get_compute_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def configure_qlora():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=get_compute_dtype(),
        bnb_4bit_use_double_quant=True,
    )


def configure_qlora_training(output_dir="./qlora_finetuned_model"):
    compute_dtype = get_compute_dtype()
    return SFTConfig(
        output_dir=output_dir,
        num_train_epochs=10,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        learning_rate=4e-4,
        weight_decay=0.01,
        fp16=compute_dtype == torch.float16,
        bf16=compute_dtype == torch.bfloat16,
        optim="paged_adamw_8bit",
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        dataset_text_field="formatted_conversation",
        max_length=512,
        packing=True,
    )


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training requires a CUDA-capable GPU.")

    compute_dtype = get_compute_dtype()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=configure_qlora(),
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    model.config.use_cache = False

    return prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=False,
    )
