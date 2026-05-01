import torch
from transformers import pipeline
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm   

# Config
MODEL_DIR = "./models/sft_lora"     # path to your LoRA SFT model
PROMPTS_PATH = "data/prompts.jsonl" # supervised prompts
OUT_PATH = "data/candidates.jsonl"  # output candidates

NUM_CANDIDATES = 4                  # per prompt
MAX_LENGTH = 256
TEMPERATURES = [0.7, 0.9, 1.1, 1.3] # varied decoding settings

# Load model & tokenizer
device = 0 if torch.cuda.is_available() else -1
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device=device
)

# Load prompts
prompts = []
with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        prompts.append(json.loads(line))

# Generate candidates with progress bar
with open(OUT_PATH, "w", encoding="utf-8") as out_f:
    for entry in tqdm(prompts, desc="Generating candidates", unit="prompt"):
        prompt = entry["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(**inputs, max_length=128, num_return_sequences=2, do_sample=True)
        for o in outputs:
            text = tokenizer.decode(o, skip_special_tokens=True)
            out_f.write(json.dumps({"prompt": prompt, "candidate": text}) + "\n")
