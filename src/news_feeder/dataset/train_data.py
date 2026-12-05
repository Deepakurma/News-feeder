import os
from huggingface_hub import login
from dotenv import load_dotenv
from datasets import load_dataset, DatasetDict

load_dotenv(override=True)

hf_token = os.getenv("HF_TOKEN")
login(hf_token)

dataset = load_dataset("json", data_files="model_train_dataset.jsonl", split="train")

split = dataset.train_test_split(test_size=0.2, seed=42)
remaining = split["test"].train_test_split(test_size=0.5, seed=42)

train_dataset = split["train"]
validation_dataset = remaining["train"]
test_dataset = remaining["test"]

data_dict = DatasetDict(
    {"train": train_dataset, "validation": validation_dataset, "test": test_dataset}
)

data_dict.push_to_hub("deepakurma/news-feeder", private=True)
