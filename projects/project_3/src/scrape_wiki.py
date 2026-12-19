"""Collect pages from the Mortal Kombat Mobile Fandom wiki through its MediaWiki API.

Why the API instead of scraping HTML: the API is the sanctioned way to read the wiki,
robots.txt allows it, and it returns clean page content without site chrome.

Wiki content is licensed CC BY-SA; every saved page keeps its source URL so answers
can credit it.

Usage:
    python src/scrape_wiki.py                 # default categories, polite rate limit
    python src/scrape_wiki.py --limit 50      # cap total pages (quick test)
"""

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

API_URL = "https://mortalkombatx-mobile.fandom.com/api.php"
WIKI_URL = "https://mortalkombatx-mobile.fandom.com/wiki/"
USER_AGENT = "KombatKompanion/0.1 (student course project; educational, non-commercial)"
REQUEST_DELAY_S = 1.0  # stay well under any rate limit

# Categories that answer the questions players actually ask:
# who to build, what gear to prioritize, how currencies and modes work.
DEFAULT_CATEGORIES = [
    "Characters",
    "Equipment",
    "Currency",
    "Challenges",
    "Buffs",
    "Debuffs",
    "Character Stats",
]
# Hub pages worth having even if they are not in one of the categories above.
DEFAULT_PAGES = ["Equipment", "Faction Wars", "Towers", "Souls", "Koins", "Alliance Credits"]

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT


def api_get(params: dict) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    resp = session.get(API_URL, params=params, timeout=30)
    resp.raise_for_status()
    time.sleep(REQUEST_DELAY_S)
    return resp.json()


def category_members(category: str) -> list[str]:
    """All article titles (namespace 0) in a category, following continuation."""
    titles, cont = [], {}
    while True:
        data = api_get({
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{category}",
            "cmnamespace": 0,
            "cmlimit": 500,
            **cont,
        })
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            return titles
        cont = data["continue"]


def html_to_text(html: str) -> str:
    """Turn rendered wiki HTML into readable plain text, keeping infobox stats."""
    soup = BeautifulSoup(html, "html.parser")
    for sel in ["script", "style", ".mw-editsection", ".toc", ".navbox", ".reference",
                ".wikia-gallery", ".gallery", "sup", ".mw-empty-elt"]:
        for el in soup.select(sel):
            el.decompose()

    # Portable infoboxes hold the stats players care about: render as "Label: value".
    for box in soup.select("aside.portable-infobox"):
        lines = []
        for item in box.select(".pi-item"):
            label = item.select_one(".pi-data-label")
            value = item.select_one(".pi-data-value")
            if label and value:
                lines.append(f"{label.get_text(' ', strip=True)}: {value.get_text(' ', strip=True)}")
        box.replace_with(soup.new_string("\n".join(lines) + "\n\n"))

    # Mark headings so the chunker can split on them later.
    for h in soup.select("h2, h3, h4"):
        h.replace_with(soup.new_string(f"\n\n## {h.get_text(' ', strip=True)}\n\n"))

    # Break lines only after block elements so inline links stay inside their sentence.
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for el in soup.find_all(["p", "li", "tr", "div", "dd", "dt", "caption"]):
        el.append("\n")
    for cell in soup.find_all(["td", "th"]):
        cell.append(" | ")

    text = soup.get_text()
    text = text.replace("\xa0", " ").replace("​", "").replace("﻿", "")  # non-breaking / zero-width spaces
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"( \| )+\s*\n", "\n", text)  # drop trailing table separators
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n\s*\n\s*(\n\s*)+", "\n\n", text)
    return text.strip()


def fetch_page(title: str) -> dict | None:
    data = api_get({"action": "parse", "page": title, "prop": "text|revid", "redirects": 1})
    if "error" in data:
        return None
    parsed = data["parse"]
    text = html_to_text(parsed["text"])
    if len(text) < 80:  # skip stubs with no real content
        return None
    return {
        "title": parsed["title"],
        "url": WIKI_URL + parsed["title"].replace(" ", "_"),
        "revid": parsed.get("revid"),
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "license": "CC BY-SA (Fandom)",
        "text": text,
    }


def safe_filename(title: str) -> str:
    return re.sub(r"[^\w\-]+", "_", title).strip("_")[:120] + ".json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", nargs="*", default=DEFAULT_CATEGORIES)
    ap.add_argument("--limit", type=int, default=0, help="max pages to fetch (0 = no cap)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    titles: list[str] = list(DEFAULT_PAGES)
    for cat in args.categories:
        members = category_members(cat)
        print(f"Category:{cat}: {len(members)} pages")
        titles += members
    titles = list(dict.fromkeys(titles))  # de-duplicate, keep order
    if args.limit:
        titles = titles[: args.limit]

    saved = skipped = 0
    for i, title in enumerate(titles, 1):
        path = OUT_DIR / safe_filename(title)
        if path.exists():
            skipped += 1
            continue
        try:
            page = fetch_page(title)
        except requests.RequestException as e:
            print(f"  [{i}/{len(titles)}] {title}: request failed ({e})")
            continue
        if page is None:
            continue
        path.write_text(json.dumps(page, ensure_ascii=False, indent=1), encoding="utf-8")
        saved += 1
        if saved % 25 == 0:
            print(f"  saved {saved} pages ({i}/{len(titles)} checked)")

    print(f"Done: {saved} new pages saved, {skipped} already on disk, in {OUT_DIR}")


if __name__ == "__main__":
    main()
