import sys, os
sys.path.append(os.path.abspath("..")) 

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from preprocessing import MODEL_NAME

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def load_model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto",
        use_kernels=False
    )

    model.eval()

    # print("Model loaded successfully!")

    # print("Device:", model.device)
    return model

# load_model()

def test_model():
    model = load_model()

    sample_input = "Hello, how are you?"
    inputs = tokenizer(sample_input, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=50)

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("Generated text:", generated_text)

# test_model()