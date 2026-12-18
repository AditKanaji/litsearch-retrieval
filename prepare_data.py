"""Step 1: download LitSearch and save the corpus, queries and gold labels to data/."""
import json

from datasets import load_dataset

from common import DATA

# ---- Corpus ----
corpus = load_dataset("princeton-nlp/LitSearch", "corpus_clean", split="full")
print("Corpus columns:", corpus.column_names)
df = corpus.to_pandas()[["corpusid", "title", "abstract", "citations"]]
df["corpusid"] = df["corpusid"].astype(str)
df["citations"] = df["citations"].apply(lambda ids: [str(i) for i in ids])
df.to_parquet(DATA / "corpus.parquet")
print(f"Saved {len(df):,} papers to data/corpus.parquet")

# ---- Queries and gold papers ----
queries = load_dataset("princeton-nlp/LitSearch", "query", split="full")
print("Query columns:", queries.column_names)
print("Example query row:", queries[0])

needed = {"query", "corpusids"}
missing = needed - set(queries.column_names)
if missing:
    raise SystemExit(
        f"Expected query columns {missing} not found. Check the printed column names "
        "above and edit the field names in this script."
    )

query_list, qrels = [], {}
for i, row in enumerate(queries):
    qid = f"ls{i:03d}"
    query_list.append({
        "id": qid,
        "query": row["query"],
        "specificity": row.get("specificity"),
        "quality": row.get("quality"),
        "source": row.get("query_set"),
    })
    qrels[qid] = {str(c): 1 for c in row["corpusids"]}

with open(DATA / "litsearch_queries.json", "w", encoding="utf-8") as f:
    json.dump(query_list, f, indent=1)
with open(DATA / "litsearch_qrels.json", "w", encoding="utf-8") as f:
    json.dump(qrels, f)
print(f"Saved {len(query_list)} LitSearch queries and their gold papers")
