import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from transformers import DataCollatorWithPadding


# Config
MODEL_NAME = "distilgpt2"
PREFS_PATH = "data/prefs.jsonl"
OUTPUT_DIR = "models/dpo_lora"
BATCH_SIZE = 2
GRAD_ACCUM = 4
EPOCHS = 3
LR = 1e-4
MAX_LENGTH = 256

# Load tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Apply LoRA adapters
lora_config = LoraConfig(
    r=4,
    lora_alpha=16,
    target_modules=["c_attn"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# Load preference dataset
records = []
with open(PREFS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        records.append({
            "prompt": obj["prompt"],
            "better": obj["better"],
            "worse": obj["worse"]
        })

dataset = Dataset.from_list(records)

# Tokenization
def tokenize_fn(example):
    better_ids = tokenizer(
        f"User: {example['prompt']}\nAssistant: {example['better']}",
        truncation=True,
        max_length=MAX_LENGTH
    )
    worse_ids = tokenizer(
        f"User: {example['prompt']}\nAssistant: {example['worse']}",
        truncation=True,
        max_length=MAX_LENGTH
    )
    return {
        "better_input_ids": better_ids["input_ids"],
        "worse_input_ids": worse_ids["input_ids"]
    }

tokenized = dataset.map(tokenize_fn)

# Custom DPO loss
def dpo_loss(model, batch):
    better_ids = torch.tensor(batch["better_input_ids"]).unsqueeze(0)
    worse_ids = torch.tensor(batch["worse_input_ids"]).unsqueeze(0)
    better_out = model(better_ids, labels=better_ids)
    worse_out = model(worse_ids, labels=worse_ids)
    better_logp = -better_out.loss
    worse_logp = -worse_out.loss
    return -(better_logp - worse_logp)

# Trainer wrapper
class DPOTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss = dpo_loss(model, inputs)
        return (loss, None) if return_outputs else loss

# Training args
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    remove_unused_columns=False,    
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    logging_dir="./logs_dpo",
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="no",
    fp16=False,
    dataloader_num_workers=0
)


def dpo_collator(features):
    better_ids = [torch.tensor(f["better_input_ids"]) for f in features]
    worse_ids  = [torch.tensor(f["worse_input_ids"])  for f in features]
    pad_id = tokenizer.pad_token_id

    better_padded = pad_sequence(better_ids, batch_first=True, padding_value=pad_id)
    worse_padded  = pad_sequence(worse_ids,  batch_first=True, padding_value=pad_id)

    return {
        "better_input_ids": better_padded,
        "worse_input_ids":  worse_padded,
    }

trainer = DPOTrainer(
    model=model,
    args=args,
    train_dataset=tokenized,
    data_collator=dpo_collator
)

# Train & save
trainer.train()
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("DPO alignment complete. Model saved to:", OUTPUT_DIR)