from preprocessing import preprocess_data
from load_data import load_data
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict

def prepare_data(random_state=42):

    dataset = load_data()

    preprocessed_dataset = preprocess_data(dataset)

    data = preprocessed_dataset["train"].to_pandas()

    # 4. Split: 80% Train / 20% Temporary
    train_data, temp_data = train_test_split(
        data,
        test_size=0.2,
        random_state=random_state,
        stratify=data["intent"]
    )

    # 5. Split: 10% Validation / 10% Test
    validation_data, test_data = train_test_split(
        temp_data,
        test_size=0.5,
        random_state=random_state,
        stratify=temp_data["intent"]
    )

    final_dataset = DatasetDict({
        "train": Dataset.from_pandas(train_data.reset_index(drop=True)),
        "validation": Dataset.from_pandas(validation_data.reset_index(drop=True)),
        "test": Dataset.from_pandas(test_data.reset_index(drop=True))
    })

    return final_dataset


# final_dataset = prepare_data()

# print(final_dataset)

# print("Train :", len(final_dataset["train"]))
# print("Validation :", len(final_dataset["validation"]))
# print("Test :", len(final_dataset["test"]))


# Train : 21497
# Validation : 2687
# Test : 2688