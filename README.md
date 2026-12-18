# Research Paper Retrieval by Research Need

Find scientific papers from a plain-language description of what you want to do.

Researchers often know their goal ("How can I train a classifier when many labels are wrong?") but not the terms the literature uses ("learning with noisy labels"). This project compares how different **document representations** (title, abstract, citation fields) and **retrieval methods** (BM25, dense embeddings, and their fusion) handle that vocabulary gap, using the [LitSearch](https://github.com/princeton-nlp/LitSearch) benchmark of 64,183 ML/NLP papers.

## Key results

| Method | LitSearch nDCG@10 | Research-need queries nDCG@10 |
| --- | --- | --- |
| BM25 (title + abstract) | 0.416 | 0.562 |
| Embeddings, all-MiniLM-L6-v2 (title + abstract) | 0.353 | 0.597 |
| **Reciprocal rank fusion of both** | **0.470** | **0.648** |

- **Fusion is the best method on both query sets**, improving on BM25 by 13% on LitSearch.
- **BM25 wins on specific queries, embeddings on broad research needs.** LitSearch queries often reuse the target paper's terms; plain-language needs do not.
- **Title + abstract is the best text field** for BM25, and weighting the two fields adds nothing over joining them.
- **Citation fields help broad needs but hurt specific queries.**

All 13 runs and metrics (nDCG@10, MAP@100, Recall@10) are produced by `evaluate.py`.

## How it works

```
LitSearch (HuggingFace)
   │
   ▼
prepare_data.py ──► data/
   │
   ├──► run_bm25.py    BM25 over a chosen field
   ├──► run_dense.py   MiniLM embeddings over a chosen field
   │
   ▼
combine.py          weighted sum or reciprocal rank fusion
   │
   ▼
runs/  ──► make_pool.py ──► annotation/ ──► evaluate.py
```

- **BM25:** [bm25s](https://github.com/xhluca/bm25s) with k1 = 1.5, b = 0.75, English stopword removal and stemming.
- **Dense retrieval:** `sentence-transformers/all-MiniLM-L6-v2`, cosine similarity over normalized 384-dimensional vectors. Embeddings are cached in `data/` after the first run.
- **Reciprocal rank fusion:** each paper scores 1/(60 + rank) in each input list; scores are summed.
- **Citation fields:** titles of in-corpus papers a paper cites (outgoing) or that cite it (incoming), appended to its title and abstract.

## Setup

Requires Python 3.10+. A CUDA GPU is recommended for embeddings (about 3 minutes per field on an RTX 3050) but not required.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# Install PyTorch with CUDA first (pick the command for your system at pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu130

pip install -r requirements.txt
```

## Usage

**1. Download the data**

```bash
python prepare_data.py
```

**2. Run retrieval**

```bash
python run_bm25.py                                  # title + abstract (default)
python run_bm25.py --field title
python run_bm25.py --field abstract
python run_bm25.py --field title_abstract_cites     # + outgoing citations
python run_bm25.py --field title_abstract_cited_by  # + incoming citations
python run_bm25.py --field title_abstract_both

python run_dense.py                                 # title + abstract (default)
python run_dense.py --field title
python run_dense.py --field abstract
```

**3. Combine runs**

```bash
python combine.py --runs bm25_title bm25_abstract --weights 0.3 0.7
python combine.py --method rrf --runs bm25_title_abstract dense_all-MiniLM-L6-v2_title_abstract
```

**4. Evaluate**

```bash
python evaluate.py
```

**5. Try your own query**

```bash
python search.py                                    # interactive prompt
python search.py "How can I detect AI-generated text?"
python search.py --abstracts --method rrf --k 20 "your query"
```

`search.py` shows the top results from BM25, embeddings and fusion side by side.

## Evaluation data

Two query sets are used:

- **LitSearch:** 597 queries with binary gold-paper labels, loaded automatically.
- **Research-need queries:** 15 plain-language queries in `my_queries.json`, each with a narrative that defines relevance. Results are graded 0 (not relevant), 1 (partially relevant) or 2 (highly relevant).

The 627 graded judgments are in `annotation/judgments.csv` (`query_id, corpusid, relevance`). They were pooled from the top 10 of every run, so every run's top 10 is fully judged. Judgments were produced by an LLM following each query's narrative.

To judge new results after adding a method:

```bash
python make_pool.py            # writes annotation/to_judge.csv with unjudged papers
# fill in the relevance column (0, 1 or 2)
python merge_judgments.py      # adds them to annotation/judgments.csv
python evaluate.py
```

## Repository structure

```
├── common.py            shared paths, data loading and document fields
├── prepare_data.py      download LitSearch
├── run_bm25.py          BM25 retrieval
├── run_dense.py         embedding retrieval
├── combine.py           weighted sum and reciprocal rank fusion
├── make_pool.py         build the judging pool
├── merge_judgments.py   save judgments
├── evaluate.py          compute metrics
├── search.py            interactive search
├── my_queries.json      research-need queries and narratives
├── runs/                ranked results for every method (top 100 per query)
└── annotation/          relevance judgments
```

`data/` is not tracked; `prepare_data.py` recreates it.

## Limitations

- 15 graded queries are enough to show trends, not to prove small differences.
- LitSearch lists only one or a few gold papers per query, so its scores undercount relevant results.
- MiniLM is a small general-domain model that truncates input at 256 tokens. Scientific models such as SPECTER2 may perform differently.
- Citation fields only use links between papers inside the corpus.

## Acknowledgments

- Ajith et al. (2024). *LitSearch: A Retrieval Benchmark for Scientific Literature Search.* EMNLP 2024.
- Cormack, Clarke and Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.
- [ranx](https://github.com/AmenRa/ranx) for evaluation.
