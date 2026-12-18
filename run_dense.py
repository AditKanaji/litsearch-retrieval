"""Step 3: embedding retrieval (cosine similarity) over one document field.

Paper embeddings are computed once and cached in data/, so later runs are fast.

Examples:
    python run_dense.py                      # MiniLM on title + abstract (B level)
    python run_dense.py --field title        # B+ level
    python run_dense.py --batch-size 32      # if the GPU runs out of memory
"""
import argparse

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from common import DATA, QUERY_SETS, TEXT_FIELDS, doc_texts, load_corpus, load_queries, save_run

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
parser.add_argument("--field", choices=TEXT_FIELDS, default="title_abstract")
parser.add_argument("--k", type=int, default=100, help="results kept per query")
parser.add_argument("--batch-size", type=int, default=64)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cpu":
    print("Warning: no GPU found. Check that you installed the CUDA build of PyTorch.")

model = SentenceTransformer(args.model, device=device)
model_slug = args.model.split("/")[-1]
corpus = load_corpus()
ids = corpus["corpusid"].tolist()

emb_path = DATA / f"emb_{model_slug}_{args.field}.npy"
if emb_path.exists():
    print(f"Loading cached embeddings from {emb_path}")
    doc_emb = np.load(emb_path)
else:
    print(f"Encoding {len(ids):,} papers (done once)...")
    doc_emb = model.encode(
        doc_texts(corpus, args.field),
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    np.save(emb_path, doc_emb)
    print(f"Saved embeddings to {emb_path}")

doc_emb = torch.from_numpy(doc_emb).to(device)

for query_set in QUERY_SETS:
    queries = load_queries(query_set)
    q_emb = model.encode(
        [q["query"] for q in queries],
        normalize_embeddings=True,
        convert_to_tensor=True,
        device=device,
    ).to(doc_emb.dtype)

    # Vectors are normalized, so the dot product is cosine similarity.
    top = torch.topk(q_emb @ doc_emb.T, k=args.k, dim=1)
    top_scores, top_idx = top.values.cpu().numpy(), top.indices.cpu().numpy()

    run = {
        q["id"]: {ids[d]: float(s) for d, s in zip(top_idx[i], top_scores[i])}
        for i, q in enumerate(queries)
    }
    save_run(run, f"dense_{model_slug}_{args.field}", query_set)
