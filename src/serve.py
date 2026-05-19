import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from chat import chat

# Config 
MODEL_DIR  = "models/dpo_lora"
MAX_LENGTH = 256

# Load DPO model (existing) 
device    = 0 if torch.cuda.is_available() else -1
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device=device
)

# DPO inference (existing) 
def dpo_chat_fn(prompt: str) -> str:
    input_text = f"User: {prompt}\nAssistant:"
    outputs = generator(
        input_text,
        max_length=MAX_LENGTH,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id
    )
    return outputs[0]["generated_text"].split("Assistant:")[-1].strip()

# Ollama chat inference (new) 
def ollama_chat_fn(
    question: str,
    history: list,
    chat_history_state: list
) -> tuple[list, list, str]:
    answer, updated_history, sources = chat(question, chat_history_state)
    source_text = "\n\n".join(
        f"**{c.get('doc', 'unknown')}**\n{c['chunk'][:300]}..."
        for c in sources
    ) if sources else "No sources retrieved."
    history = history + [
    {"role": "user",      "content": question},
    {"role": "assistant", "content": answer}
    ]
    return history, updated_history, source_text

# Gradio UI 
with gr.Blocks(title="Local RLHF Assistant") as demo:
    gr.Markdown("# Local RLHF Assistant")
    gr.Markdown("Compare the **DPO-aligned model** against **Mistral via Ollama** on the same document corpus.")

    with gr.Tabs():

        # Tab 1: existing DPO model (unchanged behaviour) 
        with gr.Tab("DPO-Aligned Model"):
            gr.Markdown("Runs the LoRA + DPO fine-tuned distilgpt2. Fully local, no Ollama required.")
            dpo_input  = gr.Textbox(lines=2, placeholder="Ask something...", label="Your question")
            dpo_output = gr.Textbox(label="Answer", interactive=False)
            dpo_btn    = gr.Button("Ask")
            dpo_btn.click(fn=dpo_chat_fn, inputs=dpo_input, outputs=dpo_output)

        # Tab 2: Ollama conversational assistant (new) 
        with gr.Tab("Document Chat (Ollama)"):
            gr.Markdown("Conversational assistant grounded in your documents. Requires `ollama serve` running locally.")

            chatbot            = gr.Chatbot(label="Conversation", height=400)
            chat_history_state = gr.State([])   # {role, content} list for Ollama
            sources_box        = gr.Markdown(label="Retrieved Sources")

            with gr.Row():
                chat_input = gr.Textbox(
                    lines=1,
                    placeholder="Ask a question about your documents...",
                    label="Your message",
                    scale=4
                )
                send_btn = gr.Button("Send", scale=1)
                clear_btn = gr.Button("Clear", scale=1)

            send_btn.click(
                fn=ollama_chat_fn,
                inputs=[chat_input, chatbot, chat_history_state],
                outputs=[chatbot, chat_history_state, sources_box]
            ).then(fn=lambda: "", outputs=chat_input)  # clear input box after send

            chat_input.submit(
                fn=ollama_chat_fn,
                inputs=[chat_input, chatbot, chat_history_state],
                outputs=[chatbot, chat_history_state, sources_box]
            ).then(fn=lambda: "", outputs=chat_input)

            clear_btn.click(
                fn=lambda: ([], [], ""),
                outputs=[chatbot, chat_history_state, sources_box]
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)