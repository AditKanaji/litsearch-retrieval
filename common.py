"""Shared helpers: folder paths, loading the corpus and queries, saving runs."""
import json
from pathlib import Path

import pandas as pd

DATA = Path("data")
RUNS = Path("runs")
ANNOTATION = Path("annotation")
for folder in (DATA, RUNS, ANNOTATION):
    folder.mkdir(exist_ok=True)

# Each document field is built from these parts, joined into one text.
FIELD_PARTS = {
    "title": ["title"],
    "abstract": ["abstract"],
    "title_abstract": ["title", "abstract"],
    # A level: citation fields (best used with BM25; embedding models cut off long text)
    "cites": ["cites"],
    "cited_by": ["cited_by"],
    "title_abstract_cites": ["title", "abstract", "cites"],
    "title_abstract_cited_by": ["title", "abstract", "cited_by"],
    "title_abstract_both": ["title", "abstract", "cites", "cited_by"],
}
FIELDS = list(FIELD_PARTS)
TEXT_FIELDS = ["title", "abstract", "title_abstract"]
QUERY_SETS = ["litsearch", "mine"]


def load_corpus():
    """Corpus as a DataFrame with columns corpusid (str), title, abstract, citations."""
    return pd.read_parquet(DATA / "corpus.parquet")


def citation_texts(corpus):
    """For each paper: titles of the papers it cites, and titles of the papers citing it.

    Only citations to papers inside the corpus can be used, since we only have their titles.
    """
    ids = corpus["corpusid"].tolist()
    title_of = dict(zip(ids, corpus["title"].fillna("")))
    cites = [[str(c) for c in lst if str(c) in title_of and str(c) != pid]
             for pid, lst in zip(ids, corpus["citations"])]

    cited_by = {pid: [] for pid in ids}
    for pid, lst in zip(ids, cites):
        for c in lst:
            cited_by[c].append(pid)

    def join_titles(paper_ids):
        return " ; ".join(title_of[c] for c in paper_ids if title_of[c])

    cites_text = [join_titles(lst) for lst in cites]
    cited_by_text = [join_titles(cited_by[pid]) for pid in ids]

    n = len(ids)
    print(f"Citation coverage: {sum(bool(t) for t in cites_text) / n:.1%} of papers cite another corpus paper, "
          f"{sum(bool(t) for t in cited_by_text) / n:.1%} are cited by one")
    return cites_text, cited_by_text


def doc_texts(corpus, field):
    """The text of each paper for one document representation."""
    if field not in FIELD_PARTS:
        raise ValueError(f"Unknown field {field!r}; choose from {FIELDS}")
    parts = FIELD_PARTS[field]
    columns = {
        "title": corpus["title"].fillna("").tolist(),
        "abstract": corpus["abstract"].fillna("").tolist(),
    }
    if "cites" in parts or "cited_by" in parts:
        columns["cites"], columns["cited_by"] = citation_texts(corpus)
    return [". ".join(columns[p][i].rstrip(". ") for p in parts if columns[p][i].strip())
            for i in range(len(corpus))]


def load_queries(query_set):
    """List of {"id", "query", ...} dicts for 'litsearch' or 'mine'."""
    path = DATA / "litsearch_queries.json" if query_set == "litsearch" else Path("my_queries.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_run(run, name, query_set):
    """A run maps query id -> {corpusid: score}."""
    with open(RUNS / f"{name}.{query_set}.json", "w", encoding="utf-8") as f:
        json.dump(run, f)
    print(f"Saved runs/{name}.{query_set}.json")


def load_run(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
