import json
import numpy as np
from sentence_transformers import SentenceTransformer, util
from collections import defaultdict

# Config
CANDIDATES_PATH = "data/candidates.jsonl"
OUT_PATH = "data/prefs.jsonl"
EMBED_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"

# Load embedding model
embedder = SentenceTransformer(EMBED_MODEL)

# Heuristic scoring function
def score_answer(prompt, answer):
    emb_prompt = embedder.encode(prompt, convert_to_tensor=True)
    emb_answer = embedder.encode(answer, convert_to_tensor=True)
    overlap = util.cos_sim(emb_prompt, emb_answer).item()
    length = len(answer.split())
    if length < 5:
        length_penalty = -0.5
    elif length > 100:
        length_penalty = -0.2
    else:
        length_penalty = 0.0
    return overlap + length_penalty

# Group candidates by prompt
grouped = defaultdict(list)
with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        grouped[obj["prompt"]].append(obj["candidate"])

# Score and generate preference pairs
outf = open(OUT_PATH, "w", encoding="utf-8")
for prompt, candidates in grouped.items():
    scores = [score_answer(prompt, ans) for ans in candidates]
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    if len(ranked) >= 2:
        better, _ = ranked[0]
        worse, _ = ranked[-1]
        record = {"prompt": prompt, "better": better, "worse": worse}
        outf.write(json.dumps(record) + "\n")

outf.close()
print(f"Preference pairs saved to {OUT_PATH}")