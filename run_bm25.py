"""Step 2: BM25 retrieval over one document field.

Examples:
    python run_bm25.py                       # title + abstract (B level)
    python run_bm25.py --field title         # B+ level
    python run_bm25.py --field abstract      # B+ level
    python run_bm25.py --field title_abstract_cites   # A level (also: title_abstract_cited_by, title_abstract_both)
"""
import argparse

import bm25s
import Stemmer

from common import FIELDS, QUERY_SETS, doc_texts, load_corpus, load_queries, save_run

parser = argparse.ArgumentParser()
parser.add_argument("--field", choices=FIELDS, default="title_abstract")
parser.add_argument("--k", type=int, default=100, help="results kept per query")
args = parser.parse_args()

corpus = load_corpus()
ids = corpus["corpusid"].tolist()
stemmer = Stemmer.Stemmer("english")

print(f"Indexing {len(ids):,} papers on field '{args.field}'...")
doc_tokens = bm25s.tokenize(doc_texts(corpus, args.field), stopwords="en", stemmer=stemmer)
retriever = bm25s.BM25()
retriever.index(doc_tokens)

for query_set in QUERY_SETS:
    queries = load_queries(query_set)
    query_tokens = bm25s.tokenize([q["query"] for q in queries], stopwords="en", stemmer=stemmer)
    docs, scores = retriever.retrieve(query_tokens, k=args.k)

    run = {}
    for i, q in enumerate(queries):
        run[q["id"]] = {
            ids[d]: float(s) for d, s in zip(docs[i], scores[i]) if s > 0
        }
    save_run(run, f"bm25_{args.field}", query_set)
