"""Ask a question and get back the most relevant wiki passages, with sources.

This is the retrieval half of the RAG chatbot. The final version passes these
passages to Claude to write a grounded answer; for now it shows what the model
would be given, which is the part that decides whether answers can be right.

Usage:
    python src/search.py "what should I spend souls on"
    python src/search.py --method tfidf "what should I spend souls on"   # tfidf, embed or hybrid
    python src/search.py            # interactive mode
"""

import re
import sys
import textwrap
from datetime import date
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics.pairwise import linear_kernel

import embeddings
import query as query_tools

INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "index" / "tfidf_index.joblib"
TOP_K = 3
MIN_SCORE = 0.05  # below this, treat the question as not covered by the sources


METHODS = ("tfidf", "embed", "hybrid")
DEFAULT_METHOD = "embed"  # best on the evaluation set; see README
RRF_K = 60        # standard constant for reciprocal rank fusion
FUSION_DEPTH = 50  # how many results from each retriever take part in the fusion


def load_index() -> dict:
    if not INDEX_PATH.exists():
        raise SystemExit("No index found. Run src/scrape_wiki.py then src/build_index.py first.")
    index = joblib.load(INDEX_PATH)
    if embeddings.EMBEDDINGS_PATH.exists():
        index["vectors"], index["embed_model"] = embeddings.load(index["chunks"])
    return index


def tfidf_scores(index: dict, query: str) -> np.ndarray:
    q = index["vectorizer"].transform([query])
    return linear_kernel(q, index["matrix"]).ravel()  # cosine similarity (TF-IDF rows are L2-normalized)


def embed_scores(index: dict, query: str) -> np.ndarray:
    if "vectors" not in index:
        raise SystemExit("No embeddings found. Run src/build_index.py (without --no-embeddings).")
    return index["vectors"] @ embeddings.embed_query(query, index["embed_model"])  # cosine (normalized)


def score_all(index: dict, query: str, method: str) -> np.ndarray:
    """A relevance score for every chunk (higher is better).

    tfidf:  keyword match; chunks under MIN_SCORE get -inf (treated as not matching).
    embed:  meaning match with neural embeddings.
    hybrid: both rankings merged with reciprocal rank fusion. Each chunk scores the sum of
            1 / (RRF_K + rank) over the two lists, so it rewards chunks that both retrievers
            rank highly, and still keeps exact-name hits that only keyword search finds.
    """
    if method == "tfidf":
        scores = tfidf_scores(index, query)
        return np.where(scores >= MIN_SCORE, scores, -np.inf)
    if method == "embed":
        return embed_scores(index, query)
    if method == "hybrid":
        fused = np.zeros(len(index["chunks"]))
        for scores in (tfidf_scores(index, query), embed_scores(index, query)):
            for rank, i in enumerate(scores.argsort()[::-1][:FUSION_DEPTH], 1):
                fused[i] += 1 / (RRF_K + rank)
        return fused
    raise ValueError(f"Unknown method {method!r}; use one of {METHODS}")


# --- Time-based questions --------------------------------------------------------------------------
RECENCY_WEIGHT = 0.15   # how much a brand-new source can gain, relative to the best relevance score
RECENCY_YEARS = 2       # sources older than this get no recency bonus
PATCH_NOTES = re.compile(r"Official (Patch|Release) Notes")


def _as_date(text: str) -> date | None:
    """'2026-10-13' or '2026-10' (approximate month) -> date; '' -> None."""
    try:
        return date.fromisoformat(text if len(text) == 10 else f"{text}-01")
    except ValueError:
        return None


def date_info(index: dict, today: str) -> dict:
    """Per-chunk recency (0..1), ended / active flags, and the newest patch notes, as of `today`."""
    cache = index.setdefault("_date_info", {})
    if today not in cache:
        now = date.fromisoformat(today)
        chunks = index["chunks"]
        recency, ended, active = np.zeros(len(chunks)), np.zeros(len(chunks), bool), np.zeros(len(chunks), bool)
        for i, c in enumerate(chunks):
            posted = _as_date(c.get("posted", ""))
            if posted and posted <= now:
                recency[i] = max(0.0, 1 - (now - posted).days / (365 * RECENCY_YEARS))
            until = c.get("valid_until", "")
            if until:
                ended[i] = until < today
                active[i] = not ended[i] and c.get("valid_from", "") <= today
        notes = sorted({(c["posted"], c["title"]) for c in chunks
                        if PATCH_NOTES.search(c["title"]) and c["posted"] and c["posted"] <= today}, reverse=True)
        cache[today] = {"recency": recency, "ended": ended, "active": active,
                        "newest_notes": [title for _, title in notes[:2]]}
    return cache[today]


def search(index: dict, query: str, k: int = TOP_K, method: str = DEFAULT_METHOD,
           today: str | None = None) -> list[tuple[float, dict]]:
    """Top-k passages as (score, chunk).

    The question's slang is expanded first (query.py). For time-based questions ("latest", "right now",
    "current season", ...), the ranking also:
      - drops events whose end date has passed,
      - adds a recency bonus, so newer sources win when relevance is close,
      - always includes the best passage from the two newest patch notes (questions about updates),
        and passages of events running today (questions about events or "now"): the best one from each
        running event first, then the others by relevance.
    """
    today = today or date.today().isoformat()
    chunks = index["chunks"]
    scores = score_all(index, query_tools.expand_slang(query), method)
    intent = query_tools.time_intent(query)
    if not intent.time:
        top = scores.argsort()[::-1][:k]
        return [(float(scores[i]), chunks[i]) for i in top if scores[i] > -np.inf]

    info = date_info(index, today)
    best = scores[np.isfinite(scores)].max(initial=0.0)
    final = np.where(info["ended"], -np.inf, scores / best if best > 0 else scores) + RECENCY_WEIGHT * info["recency"]
    pinned: list[int] = []
    if intent.update:
        for title in info["newest_notes"]:
            doc = [i for i, c in enumerate(chunks) if c["title"] == title]
            pinned.append(max(doc, key=lambda i: final[i]))
    if intent.event:
        # Every document running today gets its best-matching passage first, then the rest by relevance,
        # so that when several events overlap, none is crowded out by another's less relevant passages.
        active = [int(i) for i in np.flatnonzero(info["active"]) if i not in pinned]
        by_doc: dict[str, list[int]] = {}
        for i in active:
            by_doc.setdefault(chunks[i]["title"], []).append(i)
        firsts = sorted((max(ix, key=lambda i: final[i]) for ix in by_doc.values()), key=lambda i: -final[i])
        pinned += firsts + sorted((i for i in active if i not in firsts), key=lambda i: -final[i])
    pinned = pinned[: k - 2]  # always leave room for the best regular matches
    ranked = [int(i) for i in final.argsort()[::-1] if final[i] > -np.inf and i not in pinned]
    return [(float(final[i]), chunks[i]) for i in (pinned + ranked)[:k]]


SOURCE_LABELS = {
    "fandom_wiki": "Fandom wiki",
    "official_help_center": "Official help center",
    "summary_official": "Summary of official FAQ",
    "summary_reddit": "Summary of Reddit post",
    "summary_patch_notes": "Summary of patch notes",
}


def provenance(c: dict) -> str:
    """Source type plus the most relevant date, flagging time-limited content that has ended."""
    parts = [SOURCE_LABELS.get(c.get("source", ""), c.get("source", "source"))]
    if c.get("posted"):
        parts.append(f"posted {c['posted']}")
    if c.get("valid_until"):
        ended = c["valid_until"] < date.today().isoformat()
        parts.append(f"{'ENDED' if ended else 'runs until'} {c['valid_until']}")
    parts.append(f"collected {c.get('collected') or c.get('scraped_at', '')[:10]}")
    return ", ".join(parts)


def show(query: str, results: list[tuple[float, dict]]) -> None:
    print(f"\nQ: {query}")
    if not results:
        print("  No good match in the wiki data. (The chatbot will say it doesn't know.)")
        return
    for rank, (score, c) in enumerate(results, 1):
        body = c["text"].split("\n", 1)[-1]
        snippet = textwrap.shorten(" ".join(body.split()), 300, placeholder=" ...")
        print(f"\n  [{rank}] {c['title']} > {c['section']}   (score {score:.2f})")
        print(textwrap.indent(textwrap.fill(snippet, 88), "      "))
        print(f"      Source: {c['url']}")
        print(f"      ({provenance(c)})")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    method = DEFAULT_METHOD
    if "--method" in args:
        i = args.index("--method")
        method = args[i + 1]
        del args[i:i + 2]
    index = load_index()
    if args:
        q = " ".join(args)
        show(q, search(index, q, method=method))
        return
    print(f"Kombat Kompanion: retrieval demo ({method}). Ask a question (blank line to quit).")
    while q := input("\n> ").strip():
        show(q, search(index, q, method=method))


if __name__ == "__main__":
    main()
