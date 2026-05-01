```markdown
# Local RLHF Document Assistant

A fully local, zero-cost Reinforcement Learning from Human Feedback (RLHF) pipeline
built on small open-source language models. Demonstrates **end-to-end alignment**:
supervised fine-tuning, synthetic preference generation, reward modeling, DPO
alignment, and interactive serving — all runnable on an **8 GB RAM machine**.

---

## Features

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
│  ├─ docs/              # raw text corpus
│  ├─ prompts.jsonl      # supervised dataset
│  ├─ candidates.jsonl   # sampled answers
│  ├─ prefs.jsonl        # preference pairs
│  └─ chunks.jsonl       # document chunks
├─ models/
│  ├─ base_model/        # distilgpt2
│  ├─ sft_lora/          # SFT LoRA checkpoint
│  ├─ reward_model/      # DistilBERT reward model
│  └─ dpo_lora/          # RLHF-aligned model
├─ src/
│  ├─ ingest.py          # document ingestion & chunking
│  ├─ embed.py           # embeddings + FAISS index
│  ├─ sft_train.py       # supervised fine-tuning
│  ├─ gen_candidates.py  # candidate answer generation
│  ├─ make_prefs.py      # synthetic preference pairs
│  ├─ train_reward.py    # reward model training
│  ├─ dpo_train.py       # DPO alignment
│  └─ serve.py           # Gradio demo
├─ configs/
│  ├─ sft.yaml
│  ├─ reward.yaml
│  └─ dpo.yaml
├─ tests/
│  └─ test_ingest.py     # unit test example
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

- Designed for **8 GB RAM** machines (CPU-friendly)
- Uses **LoRA adapters** to keep fine-tuning lightweight
- **Synthetic preferences** avoid paid annotation
- Models and generated data files are gitignored — only source code,
  configs, raw docs, and prompts are committed

---

## License

MIT License. Free to use, modify, and distribute.

