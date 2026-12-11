from trl import SFTConfig, SFTTrainer
from model_loader import load_model, tokenizer
from prepare_data import prepare_data

from qlora_config import load_model

from trl import SFTTrainer, SFTConfig

def train_qlora():
    model = load_model()
    dataset = prepare_data()

    training_args = SFTConfig(
        output_dir="./qlora_finetuned_model",

        num_train_epochs=10,

        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,

        gradient_accumulation_steps=4,

        learning_rate=2e-4,
        weight_decay=0.01,

        fp16=True,
        bf16=False,

        logging_steps=20,

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        gradient_checkpointing=True,

        report_to="none",

        dataset_text_field="formatted_conversation",
        max_length=512
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer
    )

    trainer.train()

    # Sauvegarder les adaptateurs
    trainer.save_model("models/assistia_qlora")
    tokenizer.save_pretrained("models/assistia_qlora")

train_qlora()