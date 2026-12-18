"""Step 6: evaluate every run with nDCG@10, MAP and Recall@10.

LitSearch queries use the dataset's gold papers (binary labels).
Your queries use annotation/judgments.csv (0/1/2 labels), and also report what
fraction of each run's top 10 you've judged.
"""
import glob
import json

import pandas as pd
from ranx import Qrels, Run, evaluate

from common import ANNOTATION, DATA, load_run

METRICS = ["ndcg@10", "map@100", "recall@10"]


def judged_at_10(run, qrels_dict):
    fractions = []
    for qid, judged_docs in qrels_dict.items():
        top = sorted(run.get(qid, {}).items(), key=lambda x: -x[1])[:10]
        if top:
            fractions.append(sum(doc in judged_docs for doc, _ in top) / len(top))
    return sum(fractions) / len(fractions) if fractions else 0.0


def evaluate_set(query_set, qrels_dict):
    rows = []
    for path in sorted(glob.glob(f"runs/*.{query_set}.json")):
        name = path.split("/")[-1].split("\\")[-1].replace(f".{query_set}.json", "")
        run_dict = load_run(path)
        scores = evaluate(Qrels.from_dict(qrels_dict), Run.from_dict(run_dict),
                          METRICS, make_comparable=True)
        row = {"run": name, **{m: round(v, 4) for m, v in scores.items()}}
        if query_set == "mine":
            row["judged@10"] = round(judged_at_10(run_dict, qrels_dict), 3)
        rows.append(row)
    return pd.DataFrame(rows)


with open(DATA / "litsearch_qrels.json", encoding="utf-8") as f:
    litsearch_qrels = json.load(f)
print(f"\n=== LitSearch queries ({len(litsearch_qrels)}, binary gold labels) ===")
print(evaluate_set("litsearch", litsearch_qrels).to_string(index=False))

judged_path = ANNOTATION / "judgments.csv"
if judged_path.exists():
    j = pd.read_csv(judged_path, dtype={"query_id": str, "corpusid": str})
    my_qrels = {}
    for row in j.itertuples():
        my_qrels.setdefault(row.query_id, {})[row.corpusid] = int(row.relevance)
    print(f"\n=== Your queries ({len(my_qrels)}, graded 0/1/2 labels) ===")
    print(evaluate_set("mine", my_qrels).to_string(index=False))
else:
    print("\nNo judgments yet for your queries: run make_pool.py and annotate first.")
