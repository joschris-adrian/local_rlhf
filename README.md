# DocAlign - Local RLHF Document Assistant

A fully local, zero-cost Reinforcement Learning from Human Feedback (RLHF) pipeline
built on small open-source language models. Demonstrates **end-to-end alignment**:
supervised fine-tuning, synthetic preference generation, reward modeling, DPO
alignment, and interactive serving 

---

## Features

- **Conversational Document Chat** via Ollama (Mistral/Llama 3.2) with per-turn FAISS retrieval
- **Dual-mode Gradio UI** — compare DPO-aligned distilgpt2 against Ollama chat model side by side
- **Source attribution** — retrieved document chunks displayed alongside every answer
- **Supervised Fine-Tuning (SFT)** with LoRA adapters on `distilgpt2`
- **Synthetic preference generation** using candidate sampling + heuristic ranking
- **Reward model training** with DistilBERT classifier
- **Direct Preference Optimization (DPO)** alignment step
- **Retrieval-augmented Q&A** with FAISS embeddings
- **Interactive Gradio demo** (`serve.py`) for local testing
- **Reproducibility**: configs, seeds, and clear file tree

---

## Project Structure

```
local-rlhf/
├─ data/
│  ├─ docs/              # raw text corpus (committed)
│  ├─ prompts.jsonl      # supervised dataset (committed)
│  ├─ candidates.jsonl   # generated — gitignored
│  ├─ prefs.jsonl        # generated — gitignored
│  └─ chunks.jsonl       # generated — gitignored
├─ models/               # all model dirs — gitignored
│  ├─ base_model/
│  ├─ sft_lora/
│  ├─ reward_model/
│  └─ dpo_lora/
├─ src/
│  ├─ __init__.py
│  ├─ ingest.py
│  ├─ embed.py
│  ├─ sft_train.py
│  ├─ gen_candidates.py
│  ├─ make_prefs.py
│  ├─ train_reward.py
│  ├─ dpo_train.py
│  └─ serve.py
├─ configs/
│  ├─ sft.yaml
│  ├─ reward.yaml
│  └─ dpo.yaml
├─ tests/
│  ├─ test_candidate.py
│  ├─ test_dataset.py
│  ├─ test_dpo.py
│  ├─ test_embed.py
│  ├─ test_ingest.py
│  ├─ test_prefs.py
│  ├─ test_reward.py
│  ├─ test_serve.py
│  └─ test_sft.py
├─ conftest.py
├─ requirements.txt
└─ README.md
```

---

## Installation

```bash
git clone https://github.com/yourusername/local-rlhf.git
cd local-rlhf
pip install -r requirements.txt
```

---

## Usage

Run steps in order — each produces output files the next step depends on.

### 1. Document ingestion
```bash
python src/ingest.py
python src/embed.py
```

### 2. Supervised fine-tuning
```bash
python src/sft_train.py --data_path data/prompts.jsonl --output_dir models/sft_lora --epochs 3 --batch_size 2 --lr 2e-4
```

### 3. Candidate generation
```bash
python src/gen_candidates.py
```

### 4. Preference pairs
```bash
python src/make_prefs.py
```

### 5. Reward model training
```bash
python src/train_reward.py
```

### 6. DPO alignment
```bash
python src/dpo_train.py
```

### 7. Serve demo
```bash
python src/serve.py
```

Open `http://localhost:7860` in your browser.

---

## Evaluation

- **Retrieval precision**: overlap between answers and source docs
- **Preference win-rate**: aligned model vs SFT baseline
- **Hallucination checks**: retrieval overlap scoring

---

## Tests

```bash
pytest tests/
```

Expected: **10/10 passing**. The `conftest.py` at the project root and
`src/__init__.py` are required for pytest to resolve `src.*` imports.

---

## Known Compatibility Notes

These fixes are required when running with `transformers >= 4.45`:

| Script | Issue | Fix applied |
|---|---|---|
| `sft_train.py` | `overwrite_output_dir` removed | Deleted argument |
| `sft_train.py` | `evaluation_strategy` renamed | Changed to `eval_strategy="no"` |
| `train_reward.py` | `tokenizer` arg removed from `Trainer` | Changed to `processing_class` |
| `dpo_train.py` | Variable-length sequences crash collator | Added custom `dpo_collator` with padding |
| All training scripts | `overwrite_output_dir` removed | Deleted argument |

---

## Requirements

- Python ≥ 3.9
- transformers ≥ 4.45
- peft
- trl
- sentence-transformers
- faiss-cpu
- gradio
- datasets
- torch (CPU or GPU)
- accelerate

---

## Notes

- CPU-friendly
- Uses **LoRA adapters** to keep fine-tuning lightweight
- **Synthetic preferences** to avoid paid annotation
- Models and generated data files are gitignored — only source code,
  configs, raw docs, and prompts are committed

---

## Next Steps

### Performance
- [ ] **Streaming responses** — stream Ollama output token by token via `"stream": True` 
      so the UI shows text as it generates instead of waiting for the full response
- [ ] **Async Ollama calls** — move Ollama requests off the main thread to prevent 
      Gradio timeouts on slow hardware
- [ ] **Model selector in UI** — dropdown to switch between llama3.2, mistral, gemma3 
      without restarting the server
- [ ] **Smaller default model** — default `chat.yaml` to `llama3.2` or `gemma3:1b` 
      for faster first response on CPU

### Frontend
- [ ] **Document upload via UI** — upload `.txt` files directly from the Gradio interface 
      and trigger re-indexing without touching the terminal
- [ ] **Document summary tab** — one-click summary of the full indexed corpus using Ollama
- [ ] **Document manager** — view, delete, and re-index individual files from the UI

### RAG Quality
- [ ] **Chunk overlap** — add overlapping windows in `ingest.py` so context isn't 
      lost at chunk boundaries
- [ ] **Hybrid search** — combine FAISS vector search with BM25 keyword search 
      for better retrieval on short queries
- [ ] **Re-ranking** — add a cross-encoder re-ranker to score retrieved chunks 
      after FAISS retrieval

### RLHF Pipeline
- [ ] **Load SFT model via PEFT** — fix `serve.py` to load the DPO model properly 
      using `PeftModel.from_pretrained` to eliminate LoRA key warnings
- [ ] **Human feedback loop** — add thumbs up/down buttons in the Gradio UI to 
      collect real preference data and feed it back into the reward model
- [ ] **Evaluation tab** — benchmark DPO model vs Ollama on the same questions 
      and display scores side by side

### Document Management
- [ ] **PDF support** — extend `ingest.py` to handle `.pdf` files via `pymupdf`
- [ ] **Delete documents** — add ability to remove individual files and re-index
- [ ] **Chunk viewer** — show all indexed chunks in the UI so users can inspect 
      what the model is retrieving from

### Infrastructure
- [ ] **Docker** — containerise the full pipeline so setup is a single `docker-compose up`
- [ ] **HF Token config** — add `HF_TOKEN` to a `.env` file to silence auth warnings
- [ ] **Persistent chat history** — save conversation logs to disk per session

---

## License

MIT License. Free to use, modify, and distribute.
