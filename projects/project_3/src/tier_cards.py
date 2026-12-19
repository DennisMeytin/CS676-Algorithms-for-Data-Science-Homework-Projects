"""Generate a short "card" per character from a tier list summary.

A tier list names each character once, inside a long list of 10-25 names. A question like "should I
ascend dark raiden" then matches the wiki's Dark Raiden page far better than that list, so the tier list's
opinion never reaches Claude. This module adds one small section per character to the tier list
document, for example:

    ## Dark Raiden: tier list placement
    Dark Raiden is a Gold character. In the Update 7.4 community tier list ...
    - Gold list (midgame): B tier ...
    - Diamond list (endgame), at Ascended X: C tier ...
    - From the list's notes: AX Dark Raiden (Mid C): strongly advised against ...

Each card is generated from the summary itself, so it always matches the hand-checked tier lists.
A summary opts in with `character_cards: yes` in its front matter.
"""

import re

ASCENDED_MARK = "(Gold, Ascended X)"

# Which sections hold the tier lists, and how each list is described on the cards.
LISTS = {
    "Gold": ("Best Gold characters", "Gold list (midgame)",
             "Top 10, S, A, B, C, then Fool's Gold (not worth investing in)"),
    "Diamond": ("Best Diamond characters", "Diamond list (endgame)",
                "Top 10, S, A, B, C, then Unviable / No Niche"),
}
# Sections whose bullet points describe specific characters, and how each note is introduced on a card.
# A bullet goes on a character's card if it names them in full.
NOTE_SECTIONS = {
    "New Diamond characters": "The list's notes on this new character (an early prediction, not yet tested)",
    "Ascension advice": "The list's Ascension advice (it advises against ascending the Golds that update "
                        "7.4 made eligible for Stage II)",
}


def sections(body: str) -> dict[str, str]:
    parts = re.split(r"^## (.+)$", body, flags=re.M)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def find_section(secs: dict[str, str], prefix: str) -> str:
    return next((text for head, text in secs.items() if head.startswith(prefix)), "")


def tier_name(label: str) -> str:
    """'S-tier Gold characters' -> 'S tier'; 'Lowest tier, "Fool's Gold" (...)' -> "Fool's Gold tier"."""
    if label.startswith("Top 10"):
        return "Top 10 tier"
    m = re.match(r"([SABC])-tier", label)
    if m:
        return f"{m.group(1)} tier"
    m = re.search(r'"(.+?)"', label)
    if m:
        return f"{m.group(1)} tier (the lowest)"
    raise ValueError(f"Can't read the tier from {label!r}")


def parse_tiers(section_text: str) -> list[tuple[str, str]]:
    """(name, tier) pairs from paragraphs like '**S-tier Gold characters:** A, B, C.'"""
    placements = []
    for para in re.split(r"\n\s*\n", section_text):
        m = re.match(r"\*\*(.+?):\*\*\s*(.+)", " ".join(para.split()))
        if not m or "characters" not in m.group(1) and "tier" not in m.group(1):
            continue
        tier = tier_name(m.group(1))
        names = m.group(2).rstrip(".").replace(ASCENDED_MARK, "(AX)")
        for name in names.split(", "):
            placements.append((name.strip(), tier))
    return placements


def character_notes(secs: dict[str, str]) -> list[tuple[str, str]]:
    """(intro, bullet text) for every bullet point in the note sections."""
    notes = []
    for prefix, intro in NOTE_SECTIONS.items():
        text = find_section(secs, prefix)
        for bullet in re.split(r"\n(?=- )", text):
            bullet = bullet.split("\n\n")[0]  # a bullet ends at the next blank line
            if bullet.startswith("- "):
                notes.append((intro, " ".join(bullet[2:].split())))
    return notes


def build_cards(meta: dict, body: str) -> str:
    """Markdown sections, one per character, to append to the tier list document."""
    secs = sections(body)
    cards: dict[str, dict] = {}
    for list_key, (section_prefix, list_label, order) in LISTS.items():
        for name, tier in parse_tiers(find_section(secs, section_prefix)):
            ascended = name.endswith("(AX)")
            name = name.removesuffix("(AX)").strip()
            card = cards.setdefault(name, {"rarity": "Diamond", "lines": []})
            if list_key == "Gold" or ascended:
                card["rarity"] = "Gold"
            where = f"{list_label}, at Ascended X" if ascended else list_label
            card["lines"].append(f"- {where}: **{tier}**. Tiers from best to worst: {order}.")

    notes = character_notes(secs)
    version = meta.get("game_version", "")
    out = []
    for name, card in cards.items():
        lines = [f"## {name}: tier list placement", "",
                 f"{name} is a {card['rarity']} character. Placement in the community tier list for "
                 f"update {version} (community opinion, not official):", ""]
        lines += card["lines"]
        lines += [f"- {intro}: {text}" for intro, text in notes if name.lower() in text.lower()]
        out.append("\n".join(lines))
    return "\n\n".join(out)
