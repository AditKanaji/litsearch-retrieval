"""A- level: combine existing runs into a new run.

Weighted sum (title/abstract weighting): scores of each run are min-max normalized
per query to 0-1, multiplied by the weights and added.
    python combine.py --runs bm25_title bm25_abstract --weights 0.3 0.7
    python combine.py --runs bm25_title bm25_abstract --weights 0.5 0.5
    python combine.py --runs bm25_title bm25_abstract --weights 0.7 0.3

Reciprocal rank fusion (hybrid BM25 + embeddings): each paper scores 1 / (60 + rank)
in each run, summed over runs. Uses ranks only, so score scales don't matter.
    python combine.py --method rrf --runs bm25_title_abstract dense_all-MiniLM-L6-v2_title_abstract

Note: each run keeps its top 100 papers, so a paper missing from one run counts as 0 there.
"""
import argparse

from common import QUERY_SETS, RUNS, load_run, save_run

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True, help="run names, without .litsearch.json")
parser.add_argument("--weights", nargs="+", type=float, help="one weight per run (wsum only)")
parser.add_argument("--method", choices=["wsum", "rrf"], default="wsum")
parser.add_argument("--rrf-k", type=int, default=60)
parser.add_argument("--k", type=int, default=100, help="results kept per query")
parser.add_argument("--name", help="name for the new run (made automatically if left out)")
args = parser.parse_args()

if args.method == "wsum":
    if not args.weights or len(args.weights) != len(args.runs):
        raise SystemExit("Give one --weights value per run.")
    weights = args.weights
    name = args.name or "wsum_" + "_".join(
        f"{r}{round(w * 100)}" for r, w in zip(args.runs, weights))
else:
    weights = [1.0] * len(args.runs)
    name = args.name or "rrf_" + "_".join(args.runs)


def normalize(results):
    if not results:
        return {}
    lo, hi = min(results.values()), max(results.values())
    if hi == lo:
        return {d: 1.0 for d in results}
    return {d: (s - lo) / (hi - lo) for d, s in results.items()}


def rrf_scores(results):
    ranked = sorted(results, key=lambda d: -results[d])
    return {d: 1.0 / (args.rrf_k + rank) for rank, d in enumerate(ranked, start=1)}


for query_set in QUERY_SETS:
    runs = []
    for r in args.runs:
        path = RUNS / f"{r}.{query_set}.json"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Create that run first.")
        runs.append(load_run(path))

    combined = {}
    for qid in set().union(*runs):
        totals = {}
        for run, w in zip(runs, weights):
            results = run.get(qid, {})
            scores = normalize(results) if args.method == "wsum" else rrf_scores(results)
            for d, s in scores.items():
                totals[d] = totals.get(d, 0.0) + w * s
        top = sorted(totals.items(), key=lambda x: -x[1])[: args.k]
        combined[qid] = dict(top)
    save_run(combined, name, query_set)
