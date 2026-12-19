"""Chunk all collected sources and build a searchable retrieval index.

Pipeline step 2 of the RAG system:
    data/raw/*.json      (Fandom wiki pages + official help-center articles, scraped)
    sources/**/*.md      (hand-written summaries of Reddit posts, official FAQs, ...)
        ->  chunks (by section, ~1,000 characters, with overlap)
        ->  TF-IDF vectors (keyword search)      ->  data/index/tfidf_index.joblib
        ->  neural embeddings (meaning search)   ->  data/index/embeddings.npz

Usage:
    python src/build_index.py                      # both (embeddings take a minute or two)
    python src/build_index.py --no-embeddings      # TF-IDF only, a few seconds
    python src/build_index.py --model NAME         # embed with a different sentence-transformers model
"""

import argparse
import json
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

import embeddings
import tier_cards

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SOURCES_DIR = ROOT / "sources"
INDEX_DIR = ROOT / "data" / "index"

CHUNK_CHARS = 1000      # target chunk size
OVERLAP_PARAS = 1       # carry the last paragraph into the next chunk for context


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split page text on the '## Heading' markers the scraper inserts."""
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    sections = [("Overview", parts[0])]
    sections += [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    return [(h, body.strip()) for h, body in sections if body.strip()]


def chunk_section(body: str) -> list[str]:
    """Pack paragraphs into chunks of about CHUNK_CHARS, overlapping by one paragraph."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks, current = [], []
    for p in paras:
        if current and sum(len(x) for x in current) + len(p) > CHUNK_CHARS:
            chunks.append("\n\n".join(current))
            current = current[-OVERLAP_PARAS:] if OVERLAP_PARAS else []
        current.append(p)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def clean(text: str) -> str:
    """Normalize stray non-breaking and zero-width spaces left in older scrapes."""
    return text.replace("\xa0", " ").replace("​", "").replace("﻿", "")


def parse_front_matter(md: str) -> tuple[dict, str]:
    """Split a '---' metadata header (simple 'key: value' lines) from the Markdown body."""
    meta: dict = {}
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", md, flags=re.S)
    if not m:
        return meta, md
    for line in m.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            value = value.split(" #", 1)[0].strip().strip('"')  # drop trailing comments and quotes
            meta[key.strip()] = value
    return meta, md[m.end():]


def load_documents() -> list[dict]:
    """Every document as {title, url, source, posted, valid_from, valid_until, collected, text}."""
    docs = []
    for path in sorted(RAW_DIR.glob("*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        docs.append({
            "title": page["title"],
            "url": page["url"],
            "source": page.get("source", "fandom_wiki"),
            "posted": page.get("posted", ""),
            "valid_from": "",
            "valid_until": "",
            "collected": page["scraped_at"][:10],
            "text": clean(page["text"]),
        })
    for path in sorted(SOURCES_DIR.glob("*/*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        if meta.get("character_cards") == "yes":
            body = body.rstrip() + "\n\n" + tier_cards.build_cards(meta, body)
        docs.append({
            "title": meta.get("title", path.stem),
            "url": meta.get("url", ""),
            "source": f"summary_{meta.get('source', path.parent.name)}",
            "posted": meta.get("posted", "") if meta.get("posted") != "unknown" else "",
            "valid_from": meta.get("valid_from", ""),
            "valid_until": meta.get("valid_until", ""),
            "collected": meta.get("added", ""),
            "text": clean(body),
        })
    return docs


def build_chunks() -> list[dict]:
    chunks = []
    for doc in load_documents():
        for heading, body in split_sections(doc["text"]):
            for i, text in enumerate(chunk_section(body)):
                chunks.append({
                    "id": f"{doc['title']}#{heading}#{i}",
                    "title": doc["title"],
                    "section": heading,
                    "url": doc["url"],
                    "source": doc["source"],
                    "posted": doc["posted"],
                    "valid_from": doc["valid_from"],
                    "valid_until": doc["valid_until"],
                    "collected": doc["collected"],
                    # Prefix the page title so a chunk about "Scorpion" still
                    # matches a query for Scorpion even if the body never names him.
                    "text": f"{doc['title']} - {heading}\n{text}",
                })
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-embeddings", action="store_true", help="skip the neural embeddings")
    parser.add_argument("--model", default=embeddings.DEFAULT_MODEL, help="sentence-transformers model")
    args = parser.parse_args()

    chunks = build_chunks()
    if not chunks:
        raise SystemExit(f"No pages found in {RAW_DIR}. Run src/scrape_wiki.py first.")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),   # unigrams + bigrams ("faction wars", "alliance credits")
        sublinear_tf=True,
        min_df=1,
    )
    matrix = vectorizer.fit_transform(c["text"] for c in chunks)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks},
                INDEX_DIR / "tfidf_index.joblib")

    pages = len({c["title"] for c in chunks})
    sizes = sorted(len(c["text"]) for c in chunks)
    print(f"Indexed {len(chunks)} chunks from {pages} documents "
          f"(median chunk {sizes[len(sizes) // 2]} chars, vocabulary {len(vectorizer.vocabulary_):,} terms)")
    by_source: dict[str, set] = {}
    for c in chunks:
        by_source.setdefault(c["source"], set()).add(c["title"])
    for source, titles in sorted(by_source.items()):
        n = sum(1 for c in chunks if c["source"] == source)
        print(f"  {source:<24} {len(titles):>4} documents  {n:>5} chunks")
    print(f"Saved to {INDEX_DIR / 'tfidf_index.joblib'}")

    if args.no_embeddings:
        embeddings.EMBEDDINGS_PATH.unlink(missing_ok=True)  # don't leave vectors that no longer match
        return
    print(f"\nEmbedding {len(chunks)} chunks with {args.model} ...")
    vectors = embeddings.embed_passages([c["text"] for c in chunks], args.model)
    embeddings.save(vectors, [c["id"] for c in chunks], args.model)
    print(f"Saved {vectors.shape[0]} x {vectors.shape[1]} vectors to {embeddings.EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
