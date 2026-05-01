import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Config
MODEL_DIR = "models/dpo_lora"   # path to your aligned model
MAX_LENGTH = 256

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

# Inference function
def chat_fn(prompt):
    input_text = f"User: {prompt}\nAssistant:"
    outputs = generator(
        input_text,
        max_length=MAX_LENGTH,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id
    )
    answer = outputs[0]["generated_text"].split("Assistant:")[-1].strip()
    return answer

# Gradio UI
demo = gr.Interface(
    fn=chat_fn,
    inputs=gr.Textbox(lines=2, placeholder="Ask something..."),
    outputs="text",
    title="Local RLHF Assistant",
    description="Aligned model demo (LoRA + DPO). Runs fully local on 8 GB RAM."
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
