from trl import SFTTrainer
from model_loader import tokenizer
from prepare_data import prepare_data

from lora_config import configure_lora
from qlora_config import configure_qlora_training, load_model


def train_qlora():
    model = load_model()
    dataset = prepare_data()

    training_args = configure_qlora_training()

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=configure_lora(),
    )

    trainer.train()

    # Sauvegarder les adaptateurs
    trainer.save_model("models/assistia_qlora")
    tokenizer.save_pretrained("models/assistia_qlora")


if __name__ == "__main__":
    train_qlora()