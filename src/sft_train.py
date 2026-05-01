import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model

# Config
MODEL_NAME = "distilgpt2"   # small model for low memory
DATA_PATH = "data/prompts.jsonl"  # your supervised dataset
OUTPUT_DIR = "models/sft_lora"

BATCH_SIZE = 2              # keep tiny for 8 GB RAM
GRAD_ACCUM = 4              # accumulate to simulate larger batch
EPOCHS = 3
LR = 2e-4
MAX_LENGTH = 256            # truncate to fit memory

# Load tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Apply LoRA (parameter-efficient fine-tuning)
lora_config = LoraConfig(
    r=4,
    lora_alpha=16,
    target_modules=["c_attn"],  # GPT-2 attention projection
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# Dataset
# Expect prompts.jsonl with {"prompt": "...", "response": "..."}
dataset = load_dataset("json", data_files=DATA_PATH)

def tokenize_fn(example):
    text = f"User: {example['prompt']}\nAssistant: {example['response']}"
    return tokenizer(text, truncation=True, max_length=MAX_LENGTH)

tokenized = dataset.map(tokenize_fn, batched=False)

# Data collator
collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# Training args
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="no",
    fp16=False,              # disable mixed precision for CPU
    dataloader_num_workers=0 # keep low for RAM
)

# Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized.get("validation"),
    data_collator=collator
)

# Train & save
trainer.train()
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("LoRA SFT training complete. Model saved to:", OUTPUT_DIR)
