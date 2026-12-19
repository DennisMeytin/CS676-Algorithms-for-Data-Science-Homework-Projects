# CS676: Algorithms for Data Science

Dennis Meytin · Pace University · Fall 2026

This repository holds my work for CS676. Each deliverable lives in its own folder; this page says what is where.

## What is where

| Folder | Contents |
|---|---|
| [`homework/`](homework/) | The homework exercises, one folder each with the script and its report(s): [`01_lr.py`](homework/homework_1/01_lr.py) (linear regression), [`02_logreg.py`](homework/homework_2/02_logreg.py) (logistic regression), [`03_cv.py`](homework/homework_3/03_cv.py) (k-fold cross validation, with reports for k = 5, 7 and 10), [`04_tree.py`](homework/homework_4/04_tree.py) (decision tree from scratch, with reports and decision-region plots for fits 1, 2, 3 and 4, shown [below](#homework-4-decision-tree)), [`05_kmeans.py`](homework/homework_5/05_kmeans.py) (k-means clustering from scratch, plus a seed sweep and a k sweep in [`05_kmeans_sweeps.py`](homework/homework_5/05_kmeans_sweeps.py), shown [below](#homework-5-k-means-clustering))|
| [`projects/project_1/`](projects/project_1/) | **Project 1: Credibility Scoring** (see below) |
| [`projects/project_2/`](projects/project_2/) | **Project 2: PersonaForge** (see below) |
| [`projects/project_3/`](projects/project_3/) | **Project 3: Kombat Kompanion** (see below) |

## Homework 4: Decision Tree

A classification tree grown from scratch with greedy Gini splitting, run on four versions of the same toy data. Each fit widens the spread of the classes, so they overlap more. Training accuracy is 1.0 every time because the tree is grown to purity; test accuracy is the number that counts.

| Fit | Spread (sd0 / sd1) | Leaves | Depth | Test accuracy | Report | Plot |
|---|---|---|---|---|---|---|
| 1 | 0.9 / 0.8 | 5 | 4 | 1.0000 | [report](homework/homework_4/04_tree_report_fit1.md) | [plot](homework/homework_4/04_tree_regions_fit1.png) |
| 2 | 1.3 / 1.2 | 14 | 9 | 0.9167 | [report](homework/homework_4/04_tree_report_fit2.md) | [plot](homework/homework_4/04_tree_regions_fit2.png) |
| 3 | 1.6 / 1.4 | 24 | 9 | 0.8889 | [report](homework/homework_4/04_tree_report_fit3.md) | [plot](homework/homework_4/04_tree_regions_fit3.png) |
| 4 | 1.9 / 1.7 | 27 | 12 | 0.7917 | [report](homework/homework_4/04_tree_report_fit4.md) | [plot](homework/homework_4/04_tree_regions_fit4.png) |

| Fit 1 | Fit 2 |
|---|---|
| ![Fit 1 decision regions](homework/homework_4/04_tree_regions_fit1.png) | ![Fit 2 decision regions](homework/homework_4/04_tree_regions_fit2.png) |
| **Fit 3** | **Fit 4** |
| ![Fit 3 decision regions](homework/homework_4/04_tree_regions_fit3.png) | ![Fit 4 decision regions](homework/homework_4/04_tree_regions_fit4.png) |

Regenerate everything from `homework/homework_4/` with `uv run --with numpy --with matplotlib 04_tree.py --all --plot --report`.

## Homework 5: K-Means Clustering

Lloyd's algorithm from scratch in numpy, run on 270 unlabelled points drawn from three blobs the algorithm never sees. With the default seed it recovers all three blobs (purity 1.0000) in 3 passes, and inertia falls on every pass.

| Run | Result | Report | Plot |
|---|---|---|---|
| Main run (k = 3) | purity 1.0000, inertia 409.12 to 397.60 | [report](homework/homework_5/05_kmeans_report.md) | [plot](homework/homework_5/05_kmeans_clusters.png) |
| Seed sweep (seeds 0 to 99) | 78 perfect, 13 near misses, 9 collapsed | [report](homework/homework_5/05_kmeans_sweeps_report.md) | [plot](homework/homework_5/05_kmeans_sweeps.png) |
| k sweep (k = 1 to 8, best of 10 restarts) | elbow at k = 3 | [report](homework/homework_5/05_kmeans_sweeps_report.md) | [plot](homework/homework_5/05_kmeans_sweeps.png) |

Random initialisation can land in a local optimum: about 1 run in 11 collapsed, with inertia roughly four times higher than a good run, which is detectable without labels. Inertia always falls as k grows, so the elbow is read off the curve instead of minimised.

| Clusters found | Seed sweep and elbow |
|---|---|
| ![Clusters found](homework/homework_5/05_kmeans_clusters.png) | ![Seed sweep and elbow plot](homework/homework_5/05_kmeans_sweeps.png) |

Regenerate from `homework/homework_5/` with `uv run --with numpy --with matplotlib 05_kmeans.py --plot --report` and `uv run --with numpy --with matplotlib 05_kmeans_sweeps.py`.

## Project 1: Credibility Scoring

A credibility scorer for web sources, plugged into a Streamlit research chatbot. Given a URL, `score_url()` returns a score between 0 and 1 and a plain-language explanation. I extended the provided baseline with preprint, subdomain, personal-page and sponsored-content rules, a real-metadata lookup through OpenAlex (retraction status, venue type, citations), better explanations, and a re-tuned blend between the rules and a Claude judgment.

**Headline result** (37 labelled URLs, language-model layer on): mean absolute error 0.117 to 0.060, and band accuracy (HIGH/MEDIUM/LOW) 81.1% to 94.6%. The full tables, how the blend weight was chosen, and the limitations are in [`projects/project_1/RESULTS.md`](projects/project_1/RESULTS.md). The technique report is [`projects/project_1/Project1_Report.pdf`](projects/project_1/Project1_Report.pdf).

| File | What it is |
|---|---|
| `credibility.py` | The scorer (the part I changed) |
| `evaluate.py` | Scores 37 labelled URLs and reports error |
| `test_credibility.py` | 77 offline checks |
| `main.py` | The Streamlit chat app (unchanged from the starter) |
| `RESULTS.md` | Results, what changed, and what still fails |
| `Project1_Report.pdf` | The technique report |

### Running it

This project uses [uv](https://docs.astral.sh/uv/). From `projects/project_1/`:

```bash
uv sync                                   # install the pinned dependencies
uv run python test_credibility.py         # 77 checks, no API key needed
uv run python evaluate.py                 # rules only, no key, no network
uv run python evaluate.py --metadata      # adds the OpenAlex lookup (free, needs network)
```

The chat app and the language-model layer need an Anthropic API key. Copy `.env.example` to `.env`, add your own key, then:

```bash
uv run python evaluate.py --llm --metadata   # final configuration (billed to your key)
uv run streamlit run main.py                 # the chat app
```

No real keys are stored in this repository; `.env` is git-ignored.

## Project 2: PersonaForge

A small Python package where you type a request in a terminal and Claude creates characters as markdown files, edits them, and has them talk to each other. I extended the provided skeleton: I replaced its regular-expression router with real tool use (the model picks the action and fills in the arguments), made the persona files safe to manage from a model that can change them (no silent overwrites, validated edits with backup and undo), made failures readable and recoverable, and added a per-session cost estimate.

**Headline result:** the offline test suite grew from 41 to 152 tests (99.7% line coverage), and the live system ran on three models (Haiku 5.5, Sonnet 5.5, Opus 5.5) for about $0.010, $0.22 and $0.46 per session. An experiment on the most visible failure, characters asked to argue ending up agreeing, found that a "hold your position" prompt rule made no measurable difference (the patient gave in in 4 of 5 conversations either way), so the rule was removed. The full write-up and the open weaknesses are in [`projects/project_2/REPORT.md`](projects/project_2/REPORT.md), also as [`Project2_Report.pdf`](projects/project_2/Project2_Report.pdf).

| Path | What it is |
|---|---|
| `src/personaforge/` | The package (the orchestrator, persona, LLM and CLI changes are mine) |
| `tests/` | 152 offline tests, no API key needed |
| `evals/` | The agreement-drift experiment and its results |
| `report_materials/` | Raw live sessions, transcripts and personas behind the report |
| `REPORT.md` | The technical report |
| `Project2_Report.pdf` | The report as a PDF |
| `RESULTS.md` | Detailed measurements and failure notes |
| `SUBMISSION.md` | One-page summary of what changed |
| `README.md` | The professor's original README, unchanged apart from a pointer line |

### Running it

This project uses [uv](https://docs.astral.sh/uv/). From `projects/project_2/`:

```bash
uv sync                                    # install the pinned dependencies
uv run pytest                              # 152 tests, no key needed
uv run main.py --offline                   # the whole app with a scripted model, no key
```

The live app needs an Anthropic API key. Copy `.env.example` to `.env`, add your own key, then:

```bash
uv run main.py --model claude-haiku-5-5    # live (billed to your key; about a cent per session on Haiku)
```

No real keys are stored in this repository; `.env` is git-ignored.

## Project 3: Kombat Kompanion

A chatbot for Mortal Kombat Mobile players that answers questions with cited sources, built with Retrieval-Augmented Generation (RAG). It searches about 2,900 passages from the official help center, the Fandom wiki and hand-written summaries of community guides, and Claude writes each answer from the passages it is given. The Streamlit app shows the sources as cards, adds tier badges for the characters it mentions, and can read a screenshot from the game.

**Headline result:** on a fixed evaluation set, the right source was in the top 6 results for 46 of 48 questions (MRR 0.86). The first version, a keyword search, found it for 27 of the first 35 (MRR 0.62). The proposal, every step and the conclusions are in [`projects/project_3/README.md`](projects/project_3/README.md).

**Demo video:** [2 minutes on YouTube](https://youtu.be/D0-cTfUxpeo) (the narration is a computer voice).

The project was developed in its own repository, [Kombat-Kompanion](https://github.com/DennisMeytin/Kombat-Kompanion), which has the full commit history. The folder here is a copy of the final version. How to run it is in the [project README](projects/project_3/README.md#how-to-run).

No real keys are stored in this repository; `.env` is git-ignored.
