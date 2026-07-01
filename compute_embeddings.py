"""
Step 2: Compute embeddings for all 100K candidates.
Loads candidates_parsed.jsonl, converts each embedding_text to a vector.
Output:
  - embeddings.npy       (100K x 384 float32 matrix)
  - candidate_ids.json   (list of candidate_ids in same order)
"""

import json
import os
import time
import numpy as np
from sentence_transformers import SentenceTransformer

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT      = os.path.join(BASE_DIR, "candidates_parsed.jsonl")
OUT_EMB    = os.path.join(BASE_DIR, "embeddings.npy")
OUT_IDS    = os.path.join(BASE_DIR, "candidate_ids.json")

# ── config ─────────────────────────────────────────────────────────────────
MODEL_NAME = "all-MiniLM-L6-v2"   # small, fast, good quality
BATCH_SIZE = 512                   # how many texts to embed at once


def load_candidates(input_path):
    """Load all candidate texts and IDs from parsed jsonl."""
    ids   = []
    texts = []
    print("Loading candidates_parsed.jsonl...")
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ids.append(rec["candidate_id"])
            texts.append(rec["embedding_text"])
    print(f"Loaded {len(ids):,} candidates.")
    return ids, texts


def embed_chunked(text, model, max_words=150):
    """
    Same truncation problem as the JD: most candidate profiles exceed
    the model's 256-token limit (~200 words). Average candidate text is
    ~300 words. Chunk + average so the full profile contributes, not
    just the first ~150-200 words.
    """
    words = text.split()
    if len(words) <= max_words:
        return None  # caller will batch these normally
    chunks = [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    chunks = [c for c in chunks if c.strip()]
    chunk_embeddings = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
    avg = np.mean(chunk_embeddings, axis=0)
    return avg / np.linalg.norm(avg)


def compute_embeddings(texts, model, batch_size):
    """
    Embed all texts, chunking any text longer than 150 words so nothing
    gets silently truncated by the model's 256-token limit.
    Short texts are batched normally for speed; long texts are chunked
    and averaged individually.
    """
    total = len(texts)
    all_embeddings = [None] * total

    # Separate short (fast batch path) from long (needs chunking) texts
    short_idx, short_texts = [], []
    long_idx = []

    MAX_WORDS = 150
    for i, t in enumerate(texts):
        if len(t.split()) <= MAX_WORDS:
            short_idx.append(i)
            short_texts.append(t)
        else:
            long_idx.append(i)

    print(f"\n{len(short_texts):,} short profiles (single-pass) | "
          f"{len(long_idx):,} long profiles (chunked)\n")

    start = time.time()

    # ── fast path: short texts in batches ──
    print("Embedding short profiles in batches...")
    for i in range(0, len(short_texts), batch_size):
        batch = short_texts[i : i + batch_size]
        embs = model.encode(batch, show_progress_bar=False,
                             convert_to_numpy=True, normalize_embeddings=True)
        for j, emb in enumerate(embs):
            all_embeddings[short_idx[i + j]] = emb
        if (i // batch_size) % 10 == 0:
            done = min(i + batch_size, len(short_texts))
            print(f"  short: {done:,}/{len(short_texts):,}", flush=True)

    # ── slow path: long texts, chunked + averaged ──
    print("\nEmbedding long profiles (chunked + averaged)...")
    for n, idx in enumerate(long_idx):
        emb = embed_chunked(texts[idx], model, max_words=MAX_WORDS)
        all_embeddings[idx] = emb
        if n % 2000 == 0:
            elapsed = time.time() - start
            print(f"  long: {n:,}/{len(long_idx):,} | elapsed {elapsed/60:.1f}min", flush=True)

    elapsed = time.time() - start
    print(f"\nEmbedding complete in {elapsed/60:.1f} minutes.")
    return np.vstack(all_embeddings)


if __name__ == "__main__":
    # Check input exists
    if not os.path.exists(INPUT):
        print(f"ERROR: {INPUT} not found.")
        print("Run build_candidate_texts.py first.")
        exit(1)

    # Load model
    print(f"Loading model: {MODEL_NAME}")
    print("First run will download ~90MB model. Wait for it...\n")
    model = SentenceTransformer(MODEL_NAME)
    print("Model loaded.\n")

    # Load candidates
    ids, texts = load_candidates(INPUT)

    # Compute embeddings
    embeddings = compute_embeddings(texts, model, BATCH_SIZE)

    # Save
    print(f"\nSaving embeddings to {OUT_EMB} ...")
    np.save(OUT_EMB, embeddings)

    print(f"Saving candidate IDs to {OUT_IDS} ...")
    with open(OUT_IDS, "w", encoding="utf-8") as f:
        json.dump(ids, f)

    print(f"\nDone.")
    print(f"Embeddings shape : {embeddings.shape}")
    print(f"File size        : {os.path.getsize(OUT_EMB) / 1024 / 1024:.1f} MB")
    print(f"\nNext step: run rank_candidates.py")