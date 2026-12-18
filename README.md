# Research Paper Retrieval by Research Need

Compares document representations (title, abstract, title + abstract, citation fields)
and their combinations for BM25 and embedding retrieval on the LitSearch benchmark, plus my own annotated queries.

## Setup

1. Install PyTorch with CUDA using the command from https://pytorch.org/get-started/locally/
   Check it worked: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.
2. `pip install -r requirements.txt`

## Run (B level)

Run all commands from this folder.

```
python prepare_data.py     # download LitSearch into data/ (once)
python run_bm25.py         # BM25 on title + abstract
python run_dense.py        # MiniLM embeddings on title + abstract (first run encodes all papers)
python make_pool.py        # writes annotation/to_judge.csv
```

Open `annotation/to_judge.csv` in Excel or Google Sheets, fill the `relevance` column
with 0, 1 or 2 using each query's narrative, save it as CSV, then:

```
python merge_judgments.py  # adds your scores to annotation/judgments.csv
python evaluate.py         # nDCG@10, MAP, Recall@10 for every run
```

## B+ level: other fields

```
python run_bm25.py --field title
python run_bm25.py --field abstract
python run_dense.py --field title
python run_dense.py --field abstract
python make_pool.py        # only papers you haven't judged yet appear
python merge_judgments.py
python evaluate.py
```

## A- level: field weighting and hybrid ranking

Needs the B+ runs above (bm25_title, bm25_abstract).

```
python combine.py --runs bm25_title bm25_abstract --weights 0.3 0.7
python combine.py --runs bm25_title bm25_abstract --weights 0.5 0.5
python combine.py --runs bm25_title bm25_abstract --weights 0.7 0.3
python combine.py --method rrf --runs bm25_title_abstract dense_all-MiniLM-L6-v2_title_abstract
python make_pool.py
python merge_judgments.py
python evaluate.py
```

Weighted runs normalize each run's scores to 0-1 per query before adding them.
Reciprocal rank fusion scores each paper 1 / (60 + rank) in each run and adds them.
The same weightings work for embeddings: swap in the dense_..._title and dense_..._abstract runs.

## A level: citation fields

Uses only citations between papers inside the corpus; the script prints how many papers have any.

```
python run_bm25.py --field title_abstract_cites      # + titles of papers it cites
python run_bm25.py --field title_abstract_cited_by   # + titles of papers citing it
python run_bm25.py --field title_abstract_both       # + both
python make_pool.py
python merge_judgments.py
python evaluate.py
```

Compare these with `bm25_title_abstract` (no citation field). Citation fields are for BM25
only, because the embedding model cuts off text after about 256 word pieces.

## Files

- `data/` – corpus, queries, gold labels, cached embeddings
- `runs/` – one file per method and query set (`name.litsearch.json`, `name.mine.json`)
- `annotation/judgments.csv` – all your relevance judgments
- `my_queries.json` – your queries and narratives; add new ones here
