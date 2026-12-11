import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)
from peft import LoraConfig, TaskType
from trl import SFTConfig, SFTTrainer
from model_loader import load_model, tokenizer
from prepare_data import prepare_data

from lora_config import configure_lora


def train_lora():
    model = load_model()
    dataset = prepare_data()

    lora_config = configure_lora()

    sft_config = SFTConfig(
        output_dir="./lora_finetuned_model",
        num_train_epochs=10,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,

        learning_rate=4e-4,
        weight_decay=0.01,

        max_length=512,
        dataset_text_field="formatted_conversation",


        eval_strategy="steps",
        eval_steps=500,

        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        logging_steps=100,
        report_to="none",

        bf16=True,
        fp16=False,
        gradient_checkpointing=True
    )

    trainer = SFTTrainer(
        model=model,

        args=sft_config,

        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],

        processing_class=tokenizer,

        peft_config=lora_config
    )

    trainer.train()

    trainer.save_model("./lora_finetuned_model")
    tokenizer.save_pretrained("./lora_finetuned_model")

    print("Fine-tuning LoRA terminé !")


if __name__ == "__main__":
    if torch.cuda.is_available():
        print("GPU disponible. Utilisation du GPU pour l'entraînement.")
        train_lora()
    else:
        print("GPU non disponible. Utilisation du CPU pour l'entraînement.")