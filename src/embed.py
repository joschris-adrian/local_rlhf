import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = "data/chunks.jsonl"
INDEX_PATH = "data/faiss.index"
MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"

embedder = SentenceTransformer(MODEL)
texts = []
embs = []

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        texts.append(obj["chunk"])
        embs.append(embedder.encode(obj["chunk"]))

embs = np.array(embs).astype("float32")
index = faiss.IndexFlatL2(embs.shape[1])
index.add(embs)

faiss.write_index(index, INDEX_PATH)
print("FAISS index built with", len(texts), "chunks")
