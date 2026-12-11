from peft import prepare_model_for_kbit_training
import torch
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from preprocessing import MODEL_NAME


def configure_Qlora():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    return bnb_config

def load_model():
    bnb_config = configure_Qlora()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False
    )
    return model

# model = load_model()
# model = prepare_model_for_kbit_training(model)

# print("Modèle chargé en 4-bit !")
# print("GPU:", torch.cuda.get_device_name(0))
