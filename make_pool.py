"""Step 4: build the annotation pool for your own queries.

Takes the top 10 papers from every run in runs/*.mine.json, removes duplicates and
papers you've already judged, shuffles them (so you can't tell which system found
each one), and writes annotation/to_judge.csv.

Fill in the 'relevance' column with 0, 1 or 2, then run merge_judgments.py.
Rerun this script whenever you add a new method: only new papers will appear.
"""
import argparse
import glob

import pandas as pd

from common import ANNOTATION, load_corpus, load_queries, load_run

parser = argparse.ArgumentParser()
parser.add_argument("--depth", type=int, default=10)
args = parser.parse_args()

judged_path = ANNOTATION / "judgments.csv"
judged = set()
if judged_path.exists():
    old = pd.read_csv(judged_path, dtype={"query_id": str, "corpusid": str})
    judged = set(zip(old["query_id"], old["corpusid"]))

run_files = sorted(glob.glob("runs/*.mine.json"))
if not run_files:
    raise SystemExit("No runs found for your queries. Run run_bm25.py / run_dense.py first.")
print("Pooling from:", ", ".join(run_files))

pool = set()
for path in run_files:
    for qid, results in load_run(path).items():
        top = sorted(results.items(), key=lambda x: -x[1])[: args.depth]
        pool.update((qid, doc) for doc, _ in top)

new_pairs = sorted(pool - judged)
if not new_pairs:
    raise SystemExit("Nothing new to judge.")

corpus = load_corpus().set_index("corpusid")
queries = {q["id"]: q for q in load_queries("mine")}
rows = [{
    "query_id": qid,
    "query": queries[qid]["query"],
    "narrative": queries[qid].get("narrative", ""),
    "corpusid": doc,
    "title": corpus.at[doc, "title"],
    "abstract": corpus.at[doc, "abstract"],
    "relevance": "",
} for qid, doc in new_pairs]

out = pd.DataFrame(rows)
# Shuffle within each query so system order is hidden, keep queries grouped.
out = (out.sample(frac=1, random_state=42)
          .sort_values("query_id", kind="stable")
          .reset_index(drop=True))
out.to_csv(ANNOTATION / "to_judge.csv", index=False)
print(f"{len(out)} new papers to judge across {out['query_id'].nunique()} queries "
      f"({len(judged)} already judged). Open annotation/to_judge.csv")
