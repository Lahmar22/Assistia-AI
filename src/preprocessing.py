import re
import unicodedata
from transformers import AutoTokenizer
from load_data import load_data
import pandas as pd
from datasets import Dataset, DatasetDict

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def clean_text(text):
    text = str(text)
    # 1. Normalisation Unicode
    text = unicodedata.normalize("NFC", text)

    text = text.strip()

    text = re.sub(r"https?://\S+|www\.\S+"," ", text)

    text = "".join(char for char in text if unicodedata.category(char) not in ("Cc", "Cf")
        or char in "\n\t"
    )

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()  
 

def tokenize_text(text):
    text = str(text)
    tokens = text.split()
    return tokens


def subword_tokenize_text(text):
    text = str(text)
    encoded = tokenizer(
        text,
        add_special_tokens=False
    )
    token_ids = encoded["input_ids"]

    subword_tokens = tokenizer.convert_ids_to_tokens(
        token_ids
    )
    # tokenizer.save_pretrained("data/tokenizer")

    return subword_tokens, token_ids

def conversation_template(item):
    conversation = [
        {
            "role": "user",
            "content": item["instruction"]
        },
        {
            "role": "assistant",
            "content": item["response"]
        }
    ]
    formatted_conversation = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=False
    )

    return formatted_conversation

def preprocess_data(dataset):

    preprocessed_dataset = {}

    for split_name, split_data in dataset.items():

        preprocessed_data = []

        for item in split_data:

            instruction = item["instruction"]
            response = item["response"]

            # 1. Cleaning
            cleaned_instruction = clean_text(instruction)
            cleaned_response = clean_text(response)

            # 2. Word Tokenization
            instruction_tokens = tokenize_text(cleaned_instruction)
            response_tokens = tokenize_text(cleaned_response)

            # 3. Subword Tokenization
            instruction_subwords, instruction_ids = subword_tokenize_text(
                cleaned_instruction
            )

            response_subwords, response_ids = subword_tokenize_text(
                cleaned_response
            )

            # 4. Conversation Template
            formatted_conversation = conversation_template(
                {
                    "instruction": cleaned_instruction,
                    "response": cleaned_response
                }
            )

            # 5. Result
            preprocessed_item = {
                "flags": item["flags"],
                "category": item["category"],
                "intent": item["intent"],

                # Input
                "instruction": cleaned_instruction,

                # Target label
                "label": cleaned_response,

                # Original data
                "original_instruction": instruction,
                "original_response": response,

                # Tokenization
                "instruction_tokens": instruction_tokens,
                "response_tokens": response_tokens,

                "instruction_subwords": instruction_subwords,
                "response_subwords": response_subwords,

                "instruction_ids": instruction_ids,
                "response_ids": response_ids,

                # LLM training format
                "formatted_conversation": formatted_conversation
            }

            preprocessed_data.append(preprocessed_item)

        preprocessed_dataset[split_name] = Dataset.from_list(
            preprocessed_data
        )

    return DatasetDict(preprocessed_dataset)

# preprocessed_dataset = preprocess_data(load_data())
# df_processed = pd.DataFrame(preprocessed_dataset)

# print("Dimensions :", df_processed.shape)

# print(df_processed.head())