"""Step 5: after filling in annotation/to_judge.csv, add your scores to judgments.csv."""
import pandas as pd

from common import ANNOTATION

todo = pd.read_csv(ANNOTATION / "to_judge.csv", dtype={"query_id": str, "corpusid": str})
filled = todo[todo["relevance"].notna()].copy()
filled["relevance"] = filled["relevance"].astype(int)

bad = filled[~filled["relevance"].isin([0, 1, 2])]
if len(bad):
    raise SystemExit(f"Relevance must be 0, 1 or 2. Fix these rows:\n{bad[['query_id', 'corpusid', 'relevance']]}")

judged_path = ANNOTATION / "judgments.csv"
new = filled[["query_id", "corpusid", "relevance"]]
if judged_path.exists():
    old = pd.read_csv(judged_path, dtype={"query_id": str, "corpusid": str})
    new = pd.concat([old, new]).drop_duplicates(["query_id", "corpusid"], keep="last")
new.to_csv(judged_path, index=False)

remaining = len(todo) - len(filled)
print(f"Merged {len(filled)} judgments; judgments.csv now has {len(new)}.")
if remaining:
    print(f"{remaining} rows in to_judge.csv are still blank. Rerun make_pool.py to list them again.")
