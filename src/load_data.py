from datasets import load_dataset

def load_data():
    dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    return dataset

# data = load_data()

# print(data)