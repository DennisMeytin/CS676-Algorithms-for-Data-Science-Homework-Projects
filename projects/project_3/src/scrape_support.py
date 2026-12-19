"""Collect official articles from the WB Games Mortal Kombat Mobile help center.

The help center hosts the official patch notes, game-mode guides (Krypt, Klash Towers,
Realm Klash, Kameos, ...) and FAQs (Kombat Pass, free Souls, Webstore). It is read through
the help center's public API, which the site's robots.txt allows. Troubleshooting and
account-management sections are skipped because they are not game advice.

Usage:
    python src/scrape_support.py
"""

import json
import time
from datetime import datetime, timezone

import requests

from scrape_wiki import OUT_DIR, USER_AGENT, html_to_text, safe_filename

API_BASE = "https://mortalkombatgamessupport.wbgames.com/api/v2/help_center/en-us"
REQUEST_DELAY_S = 1.0

SECTIONS = {
    360011695053: "Announcements (patch notes)",
    360005120513: "General",
    360000344048: "Guides",
}
# Skipped on purpose: 360005122593 Troubleshooting, 45579997958163 WB Games Accounts.

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT


def section_articles(section_id: int) -> list[dict]:
    """All articles in a section (the API returns full article bodies), following pagination."""
    url = f"{API_BASE}/sections/{section_id}/articles.json?per_page=100"
    articles = []
    while url:
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        articles += data["articles"]
        url = data.get("next_page")
        time.sleep(REQUEST_DELAY_S)
    return articles


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scraped_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    saved = 0
    for section_id, section_name in SECTIONS.items():
        articles = section_articles(section_id)
        print(f"{section_name}: {len(articles)} articles")
        for a in articles:
            if a.get("draft"):
                continue
            text = html_to_text(a["body"] or "")
            if len(text) < 80:
                continue
            page = {
                "title": a["title"].strip(),
                "url": a["html_url"],
                "source": "official_help_center",
                "section": section_name,
                "posted": a["created_at"][:10],
                "scraped_at": scraped_at,
                "license": "Official WB Games content; summarized and linked, not redistributed",
                "text": text,
            }
            path = OUT_DIR / ("support_" + safe_filename(page["title"]))
            path.write_text(json.dumps(page, ensure_ascii=False, indent=1), encoding="utf-8")
            saved += 1
    print(f"Done: {saved} articles saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
