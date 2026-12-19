"""Ask Kombat Kompanion a question and get a written answer with sources.

This is the full RAG loop: search.py finds the most relevant passages, then
Claude writes an answer using only those passages, citing each claim as [1],
[2], ... If the passages don't cover the question, it says it doesn't know
instead of guessing.

Needs an Anthropic API key in a .env file in the project root (see .env.example):
    ANTHROPIC_API_KEY=...

Usage:
    python src/answer.py "should I ascend dark raiden"
    python src/answer.py --show-passages "how do survivor multipliers stack"
    python src/answer.py            # interactive mode
"""

import json
import os
import re
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import anthropic

from search import SOURCE_LABELS, load_index, provenance, search

ROOT = Path(__file__).resolve().parent.parent
MODEL = "claude-opus-5-5"
K_PASSAGES = 6  # more than search.py shows, since TF-IDF often ranks the best passage 3rd or lower
MAX_CARDS = 20  # character cards added for a screenshot (they are short); a whole collection page has ~18

SYSTEM_PROMPT = """\
You are Kombat Kompanion, a helper for players of the mobile game Mortal Kombat Mobile \
(new, returning and current players). You answer questions about which characters to get, \
which equipment to prioritize, game modes, and where to spend or save currencies.

Answer using only the numbered passages you are given. Each passage says where it comes from:
- "Official help center" and "Summary of official FAQ" are from the game's publisher.
- "Fandom wiki" is a community wiki. It can be out of date, and it has no pages for some newer characters.
- "Summary of Reddit post" is community opinion or community testing. Say so when you use it \
(for example "according to the community tier list").
- Text marked "Player note (project author)" is the project author's own experience. Present it as \
a player's experience, not as fact.

Rules:
- If the question is not about Mortal Kombat Mobile, say in one sentence that you only help with \
Mortal Kombat Mobile, and stop.
- Cite every claim with the passage number in square brackets, like [2] or [2][5]. Never write \
ranges such as [2-6]. Only cite passages you actually used.
- If the passages don't answer the question, say plainly that you don't have that information, and \
mention what related information you do have, if any. Never fill gaps from your own memory of the \
game, because the game changes often and the passages are the only reliable source here.
- Pay attention to dates. You are told today's date. If a passage describes an event or offer whose \
end date has passed (marked ENDED), say it has ended. If a passage is tied to a game version or is \
old, mention that it may be outdated. If the question asks about "now" or "the latest" and the \
passages can't tell you what is current, say so.
- If passages disagree, say so and prefer the official and more recent one.
- Keep answers short and practical: a direct answer first, then the key reasons. Use a short list \
when it helps. Use plain words; explain game terms the first time (for example, "FX means Fusion 10").
"""


def load_api_key() -> None:
    """Load ANTHROPIC_API_KEY from .env into the environment, without printing it."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name.strip() == "ANTHROPIC_API_KEY":
                os.environ["ANTHROPIC_API_KEY"] = value.strip().strip('"').strip("'")
                return
    raise SystemExit("No API key found. Put ANTHROPIC_API_KEY=... in a .env file in the project root.")


def format_passages(results: list[tuple[float, dict]]) -> str:
    blocks = []
    for n, (_, c) in enumerate(results, 1):
        body = c["text"].split("\n", 1)[-1].strip()
        blocks.append(
            f"[{n}] {c['title']} > {c['section']}\n"
            f"Source: {provenance(c)}\n"
            f"URL: {c['url']}\n\n{body}"
        )
    return "\n\n---\n\n".join(blocks)


REFUSAL_TEXT = "Sorry, I can't help with that question."
# If a safety filter declines a request, the API retries it on a fallback model.
FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


def user_content(question: str, results: list[tuple[float, dict]], image: dict | None = None,
                 screen: dict | None = None) -> list[dict]:
    """The user turn: optional screenshot, today's date, numbered passages, then the question."""
    passages = format_passages(results) if results else "(No passages matched this question.)"
    text = f"Today's date: {date.today().isoformat()}\n\n"
    if screen:
        names = ", ".join(screen["characters"]) or "none recognized"
        details = "; ".join(screen.get("details", [])) or "none"
        text += (f"The player attached a screenshot from the game (shown above). It shows: {screen['screen']}. "
                 f"Characters recognized in it: {names}. Details read from it: {details}. Use the screenshot only to see what the player has "
                 "or is being offered; take all advice from the passages. The tier list cards were matched "
                 "to these names automatically: if a card's character name differs from the name on the "
                 "screenshot, say which card you used, or that you have no card for that character.\n\n")
    text += f"Passages:\n\n{passages}\n\nQuestion: {question}"
    content = [image_block(image)] if image else []
    return content + [{"type": "text", "text": text}]


def ask_claude(client: anthropic.Anthropic, question: str, results: list[tuple[float, dict]]) -> str:
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": user_content(question, results)}],
        **FALLBACK,
    )
    if response.stop_reason == "refusal":
        return REFUSAL_TEXT
    return "".join(block.text for block in response.content if block.type == "text").strip()


def stream_answer(client: anthropic.Anthropic, question: str, results: list[tuple[float, dict]],
                  image: dict | None = None, screen: dict | None = None) -> Iterator[str]:
    """Same as ask_claude, but yields the answer piece by piece as it is written (for the web app)."""
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": user_content(question, results, image, screen)}],
        **FALLBACK,
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "\n\n" + REFUSAL_TEXT


# --- Screenshots -----------------------------------------------------------------------------------
# A player can attach a screenshot (their roster, a pack offer, the event screen). Claude first reads
# it and lists the characters it can see; those names are then looked up in the index (mainly the
# tier list character cards), so the advice still comes from the sources, not from Claude's memory.

SCREENSHOT_PROMPT = """\
This is a screenshot from the mobile game Mortal Kombat Mobile. Return:
- screen: one short sentence on what screen it shows, naming the game mode or feature (for example \
"character collection", "Survivor mode in Realm Klash", "Krypt", "Kombat Pass trials", "event tower \
rewards", "talents").
- characters: every character whose name you can read, written exactly as the game writes it, \
including variant prefixes such as "Klassic", "MK11", "Kold" or "Dark". Leave out characters whose \
name you can't read; don't guess from the artwork.
- details: up to 8 short facts printed on the screen that a player might ask about, such as bonuses, \
requirements, rewards, prices, timers or task goals (for example "Featured character bonus: \
Nightwolf x3.0-5.0", "Requirements: Gold Fusion VII, Diamond Fusion V"). Copy numbers exactly. \
Leave out the player's name, level, title and currency balances.
If it is not a Mortal Kombat Mobile screenshot, say so in screen and return empty lists."""

SCREEN_SCHEMA = {
    "type": "object",
    "properties": {
        "screen": {"type": "string"},
        "characters": {"type": "array", "items": {"type": "string"}},
        "details": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["screen", "characters", "details"],
    "additionalProperties": False,
}


def image_block(image: dict) -> dict:
    """image = {"data": base64 string, "media_type": "image/png" | "image/jpeg" | ...}"""
    return {"type": "image", "source": {"type": "base64", "media_type": image["media_type"], "data": image["data"]}}


def read_screenshot(client: anthropic.Anthropic, image: dict) -> dict:
    """{"screen": short description, "characters": [names]} read from a game screenshot."""
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCREEN_SCHEMA}},
        messages=[{"role": "user", "content": [image_block(image), {"type": "text", "text": SCREENSHOT_PROMPT}]}],
        **FALLBACK,
    )
    if response.stop_reason == "refusal":
        return {"screen": "unreadable", "characters": [], "details": []}
    text = "".join(block.text for block in response.content if block.type == "text")
    data = json.loads(text)
    names = list(dict.fromkeys(n.strip() for n in data["characters"] if n.strip()))  # drop repeats
    details = [d.strip() for d in data["details"] if d.strip()][:8]
    return {"screen": data["screen"].strip(), "characters": names, "details": details}


CARD_SUFFIX = ": tier list placement"


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def find_cards(index: dict, names: list[str]) -> list[tuple[float, dict]]:
    """The tier list card for each name: an exact name match if there is one, else the closest card."""
    cards = [c for c in index["chunks"] if c["section"].endswith(CARD_SUFFIX)]
    by_name: dict[str, list[dict]] = {}
    for c in cards:
        by_name.setdefault(_norm(c["section"][: -len(CARD_SUFFIX)]), []).append(c)
    found: list[tuple[float, dict]] = []
    for name in names:
        exact = by_name.get(_norm(name))
        if exact:
            found += [(1.0, c) for c in exact]
            continue
        for score, c in search(index, f"{name} tier list placement", k=10):
            if c["section"].endswith(CARD_SUFFIX):
                found.append((score, c))
                break
    return found


def gather_passages(index: dict, question: str, screen: dict | None = None) -> list[tuple[float, dict]]:
    """Passages for the question. With a screenshot, also passages about what the screen shows (its mode
    and details, searched separately so they don't drown out the question) and the character cards for
    the names on it."""
    results = search(index, question, k=K_PASSAGES)
    if not screen:
        return results
    about_screen = " ".join([screen["screen"], *screen.get("details", [])])
    extra = search(index, about_screen, k=4)
    cards = find_cards(index, screen["characters"])[:MAX_CARDS]
    merged, seen = [], set()
    for score, c in cards + results + extra:
        if c["id"] not in seen:
            seen.add(c["id"])
            merged.append((score, c))
    return merged


def cited_sources(answer: str, results: list[tuple[float, dict]]) -> list[str]:
    """One line per cited page; passages from the same page are grouped, e.g. [1][2][4]."""
    pages: dict[str, dict] = {}
    for n, (_, c) in enumerate(results, 1):
        if f"[{n}]" in answer:
            page = pages.setdefault(c["url"], {"nums": [], "chunk": c})
            page["nums"].append(n)
    lines = []
    for url, page in pages.items():
        c = page["chunk"]
        label = SOURCE_LABELS.get(c.get("source", ""), "source")
        nums = "".join(f"[{n}]" for n in page["nums"])
        lines.append(f"  {nums} {c['title']} ({label}): {url}")
    return lines


def answer(client: anthropic.Anthropic, index: dict, question: str, show_passages: bool = False) -> None:
    results = search(index, question, k=K_PASSAGES)
    if show_passages:
        print("\nPassages given to Claude:")
        for n, (score, c) in enumerate(results, 1):
            print(f"  [{n}] {c['title']} > {c['section']}   (score {score:.2f})")
    try:
        text = ask_claude(client, question, results)
    except anthropic.AuthenticationError:
        raise SystemExit("The API key was rejected. Check ANTHROPIC_API_KEY in .env.")
    except anthropic.RateLimitError:
        print("Rate limited by the API. Wait a moment and try again.")
        return
    except anthropic.APIStatusError as e:
        print(f"API error ({e.status_code}): {e.message}")
        return
    except anthropic.APIConnectionError:
        print("Couldn't reach the API. Check your internet connection.")
        return
    print()
    print(text)
    sources = cited_sources(text, results)
    if sources:
        print("\nSources:")
        print("\n".join(sources))


def main() -> None:
    args = sys.argv[1:]
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252, which garbles dashes
    show_passages = "--show-passages" in args
    args = [a for a in args if a != "--show-passages"]
    load_api_key()
    client = anthropic.Anthropic()
    index = load_index()
    if args:
        answer(client, index, " ".join(args), show_passages)
        return
    print("Kombat Kompanion. Ask a question (blank line to quit).")
    while q := input("\n> ").strip():
        answer(client, index, q, show_passages)


if __name__ == "__main__":
    main()
