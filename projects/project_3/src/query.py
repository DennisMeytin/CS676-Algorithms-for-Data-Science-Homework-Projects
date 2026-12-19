"""Prepare a player's question before searching: expand game slang and detect time-based questions.

1. Slang. Players write "should I AX her?" or "best use of DKs". The embedding model has never seen this
   game's abbreviations, so each known abbreviation gets its full form added to the query (the original
   word stays, so exact keyword matches still work).
2. Time. Questions like "what changed in the latest update" or "what events are running right now" are
   about dates, not words. time_intent() flags them so search.py can prefer recent sources, drop events
   that have ended, and always include the newest patch notes or the events running today.
"""

import re
from dataclasses import dataclass

# Abbreviation -> what to add to the query. Matched as whole words, case-insensitive.
GLOSSARY = {
    "ax": "Ascended X Ascension",
    "asc": "Ascension",
    "ascend": "Ascension",
    "fx": "Fusion 10",
    "f10": "Fusion 10",
    "dk": "Dragon Krystals",
    "dks": "Dragon Krystals",
    "kp": "Kombat Pass",
    "rk": "Realm Klash",
    "fw": "Faction Wars",
    "kt": "Klash Towers",
    "bb": "Block Breaker",
    "dot": "damage over time",
    "f2p": "free to play",
    "p2p": "pay to play",
    "sp1": "special attack 1",
    "sp2": "special attack 2",
    "sp3": "special attack 3",
    "xray": "X-Ray",
}
# Character nicknames ("Noob", "Sub", "Hanzo") are deliberately not expanded: the embedding model already
# links them to the right characters, and adding the full name pulled up the general wiki page for that
# character over the specific version asked about (see README).

TIME_WORDS = r"latest|newest|most recent|recent(?:ly)?|current(?:ly)?|now|right now|today|tonight|this (?:week|month|season)|at the moment|still|upcoming|coming soon|next"
UPDATE_WORDS = r"update|updates|patch|patches|changed|changes|change|new"
EVENT_WORDS = r"events?|seasons?|running|going on|kombat pass|pass|towers?|sales?|offers?|store|live|now|currently|at the moment"


@dataclass
class TimeIntent:
    time: bool = False     # the question is about what is recent or current
    update: bool = False   # ... about the latest update or patch
    event: bool = False    # ... about events, seasons or offers running now


def _has(pattern: str, text: str) -> bool:
    return re.search(rf"\b(?:{pattern})\b", text, flags=re.I) is not None


def expand_slang(query: str) -> str:
    additions = [full for short, full in GLOSSARY.items()
                 if re.search(rf"\b{re.escape(short)}\b(?!-)", query, flags=re.I)
                 and full.lower() not in query.lower()]
    return query if not additions else f"{query} ({'; '.join(additions)})"


def time_intent(query: str) -> TimeIntent:
    if not _has(TIME_WORDS, query):
        return TimeIntent()
    return TimeIntent(time=True, update=_has(UPDATE_WORDS, query), event=_has(EVENT_WORDS, query))
