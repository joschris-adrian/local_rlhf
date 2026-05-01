import os, json
from pathlib import Path

DATA_DIR = "data/docs"
OUT_PATH = "data/chunks.jsonl"
CHUNK_SIZE = 200  # words

def chunk_text(text, size=CHUNK_SIZE):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

outf = open(OUT_PATH, "w", encoding="utf-8")
for fname in Path(DATA_DIR).glob("*.txt"):
    with open(fname, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = chunk_text(text)
    for c in chunks:
        outf.write(json.dumps({"doc": fname.name, "chunk": c}) + "\n")
outf.close()
print("Document chunks saved to", OUT_PATH)
