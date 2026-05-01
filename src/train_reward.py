import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# Config
PREFS_PATH = "data/prefs.jsonl"
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "models/reward_model"
BATCH_SIZE = 4
EPOCHS = 3
LR = 2e-5
MAX_LENGTH = 256

# Load dataset
records = []
with open(PREFS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        prompt = obj["prompt"]
        better = obj["better"]
        worse = obj["worse"]
        records.append({"text": f"Prompt: {prompt}\nAnswer: {better}", "label": 1})
        records.append({"text": f"Prompt: {prompt}\nAnswer: {worse}", "label": 0})

dataset = Dataset.from_list(records)

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length"
    )

tokenized = dataset.map(tokenize_fn, batched=True)

# Model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

# Training args
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LR,
    logging_dir="./logs_reward",
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="no",
    fp16=False,
    dataloader_num_workers=0
)

# Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized,
    processing_class=tokenizer
)

# Train & save
trainer.train()
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("Reward model training complete. Model saved to:", OUTPUT_DIR)