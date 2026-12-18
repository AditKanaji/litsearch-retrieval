"""Try your own query: shows the top papers from BM25, embeddings, and their fusion.

Doesn't write anything to runs/ or annotation/, so it won't change your results.

Examples:
    python search.py                                   # type queries one after another
    python search.py "How can I detect AI-generated text?"
    python search.py --method rrf --k 20 "your query"  # one method, more results
    python search.py --abstracts "your query"          # also print the start of each abstract
"""
import argparse

import bm25s
import numpy as np
import Stemmer
import torch
from sentence_transformers import SentenceTransformer

from common import DATA, doc_texts, load_corpus

parser = argparse.ArgumentParser()
parser.add_argument("query", nargs="*", help="query text (leave out to type queries interactively)")
parser.add_argument("--method", choices=["bm25", "dense", "rrf", "all"], default="all")
parser.add_argument("--k", type=int, default=10, help="results to show")
parser.add_argument("--abstracts", action="store_true", help="show the start of each abstract")
args = parser.parse_args()

FIELD = "title_abstract"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEPTH = 100  # results per method used for fusion, same as the experiments

corpus = load_corpus()
ids = corpus["corpusid"].tolist()
titles = corpus["title"].fillna("").tolist()
abstracts = corpus["abstract"].fillna("").tolist()

print("Building BM25 index...")
stemmer = Stemmer.Stemmer("english")
bm25 = bm25s.BM25()
bm25.index(bm25s.tokenize(doc_texts(corpus, FIELD), stopwords="en", stemmer=stemmer, show_progress=False),
           show_progress=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(MODEL, device=device)
emb_path = DATA / f"emb_{MODEL.split('/')[-1]}_{FIELD}.npy"
if not emb_path.exists():
    raise SystemExit(f"{emb_path} not found. Run run_dense.py first.")
doc_emb = torch.from_numpy(np.load(emb_path)).to(device)


def bm25_search(query):
    docs, scores = bm25.retrieve(bm25s.tokenize([query], stopwords="en", stemmer=stemmer, show_progress=False),
                                 k=DEPTH, show_progress=False)
    return [(int(d), float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]


def dense_search(query):
    q = model.encode([query], normalize_embeddings=True, convert_to_tensor=True, device=device).to(doc_emb.dtype)
    top = torch.topk(q @ doc_emb.T, k=DEPTH, dim=1)
    return [(int(d), float(s)) for d, s in zip(top.indices[0].cpu(), top.values[0].cpu())]


def rrf(*rankings, k=60):
    totals = {}
    for ranking in rankings:
        for rank, (d, _) in enumerate(ranking, start=1):
            totals[d] = totals.get(d, 0.0) + 1.0 / (k + rank)
    return sorted(totals.items(), key=lambda x: -x[1])


def show(name, results):
    print(f"\n--- {name} ---")
    if not results:
        print("  (no matches)")
    for rank, (d, score) in enumerate(results[: args.k], start=1):
        print(f"{rank:>3}. [{score:.3f}] {titles[d]}  (id {ids[d]})")
        if args.abstracts:
            print(f"       {abstracts[d][:200]}...")


def run(query):
    b, e = bm25_search(query), dense_search(query)
    if args.method in ("bm25", "all"):
        show("BM25 (title + abstract)", b)
    if args.method in ("dense", "all"):
        show("Embeddings (MiniLM, title + abstract)", e)
    if args.method in ("rrf", "all"):
        show("Fusion (reciprocal rank fusion of both)", rrf(b, e))


if args.query:
    run(" ".join(args.query))
else:
    print("Type a query and press Enter (empty line to quit).")
    while True:
        try:
            query = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        run(query)
