# Kombat Kompanion

**An AI helper for Mortal Kombat Mobile players, built with Retrieval-Augmented Generation (RAG).**

> Unofficial fan project for a university AI/ML course. Not affiliated with or endorsed by
> Warner Bros. Games or NetherRealm Studios. Game information comes from the community-run
> [Mortal Kombat Mobile Fandom wiki](https://mortalkombatx-mobile.fandom.com/) (CC BY-SA).

**Status:** Final submission (December 18). Run the web app with `streamlit run app.py`; results are in Section 3.

**Demo video:** [Watch the 2-minute demo on YouTube](https://youtu.be/D0-cTfUxpeo) (the narration is a computer voice).

## Summary

Kombat Kompanion is a RAG chatbot that helps new, returning and current Mortal Kombat Mobile
players find game information in one place, with sources cited. The proposal is in Section 1.
The initial work, in Section 2, is a Fandom wiki scraper using the MediaWiki API (291 pages
collected), section-based chunking, and a TF-IDF retrieval demo, with first results and lessons
learned. Since then it has added the official help center, hand-written Reddit summaries, and
Claude-generated answers with citations (`src/answer.py`), a 50-question evaluation set, semantic
search with neural embeddings, per-character tier list cards, a slang glossary and date-aware retrieval.
Together these raised retrieval from 27 of 35 test questions answered in the top 6 (MRR 0.62) to 46 of 48
(MRR 0.86). The final version is a Streamlit web app (`app.py`) that shows each answer's sources as cards, tier
badges for the characters it mentions, and can read a screenshot from the game. Section 3 has the results
and conclusions.

---

## 1. Project proposal

### Description

Kombat Kompanion is a chatbot that answers questions about Mortal Kombat Mobile:
which characters to build, which equipment to prioritize, where each currency is
best spent (and where it is wasted), and how the game modes work. It answers from
real community sources and links to each source it used, so players can check the answer.

### Why this project

I have played Mortal Kombat Mobile on and off since 2016. After a long break I came
back and was completely lost: new characters, new systems, new currencies, and changed
rules. The information exists, but it is scattered across the Fandom wiki, the official
patch notes, Reddit and Discord, and finding the answer to one simple question means
checking all of them.

New, returning and current players all run into this. A chatbot that can answer a
plain-English question in one place, and show where the answer came from, solves the
problem directly. It is also a natural fit for RAG: the knowledge is too specific and
changes too often for an LLM to know reliably on its own, so the model has to be
grounded in up-to-date sources.

### Objectives

1. **Collect** game knowledge from permitted sources into a local dataset, with the source URL and collection date kept for every page.
2. **Retrieve** the passages relevant to a player's question accurately.
3. **Answer** with an LLM that uses only the retrieved passages, cites them, and says "I don't know" when the sources don't cover the question instead of making something up.
4. **Evaluate** the system with a fixed set of test questions, measuring retrieval accuracy, answer correctness, and whether it refuses when it should.
5. **Deliver** a simple chat interface any player can use.

### Planned approach

The system is a standard RAG pipeline:

```
 Fandom wiki (MediaWiki API) ──┐
 Official help center (API) ───┼─> clean text ─> chunk by section ─> embed ─> vector store
 Hand-written summaries ───────┘                                               │
 (Reddit posts, official FAQs)                                                 v
 Player question ─> embed ─> retrieve top-k passages ─> Claude writes answer with citations
```

| Stage | Prototype (now) | Final version (Dec 18) |
|---|---|---|
| Data collection | Fandom wiki via its MediaWiki API, about 300 pages: characters, equipment, currencies, challenges, buffs and debuffs | Same, plus the official help center (patch notes, guides, FAQs), hand-written summaries of selected Reddit posts, and a refresh script. *(Help center and first summaries added Dec 5.)* |
| Chunking | Split by section heading, about 1,000 characters, one-paragraph overlap | Tune chunk size based on evaluation results |
| Retrieval | TF-IDF keyword vectors and cosine similarity (scikit-learn) | Neural embeddings (sentence-transformers) in a vector database (ChromaDB), compared against the TF-IDF baseline |
| Generation | Added Dec 6: `src/answer.py` | Claude via the Anthropic API, with a system prompt that requires citations and refusal when the sources don't cover a question |
| Interface | Command line | Streamlit chat app |
| Evaluation | Spot checks | A test set of about 30 questions with known answers |

### Technologies

- **Python 3.12**
- **requests** and **BeautifulSoup**: wiki API access and HTML cleanup
- **scikit-learn**: TF-IDF baseline retriever
- **sentence-transformers** and **NumPy**: embeddings, stored as a plain array (the plan named ChromaDB;
  see "Semantic search" in Section 2 for why it wasn't needed)
- **Anthropic API (Claude)**: answer generation
- **Streamlit** and **Altair**: web app and charts

### Data sources and ground rules

Every source was checked before use. These rules apply to the whole project:

| Source | Decision | Reason |
|---|---|---|
| [MK Mobile Fandom wiki](https://mortalkombatx-mobile.fandom.com/) | **Used**, through the official MediaWiki API | The wiki's robots.txt allows API access. Content is CC BY-SA, so every answer credits and links its source. About 500 articles, actively maintained. |
| [Official MK Mobile help center](https://mortalkombatgamessupport.wbgames.com/hc/en-us/categories/360000121408-Mortal-Kombat-Mobile) (WB Games support) | **Used**, through its public help-center API | Hosts the official patch notes (37 articles), game-mode guides and FAQs. Its robots.txt allows the articles and the API. Each article keeps its publication date, so the bot can tell new information from old. Troubleshooting and account-management articles are skipped. |
| [mortalkombatmobile.com](https://mortalkombatmobile.com/) | **Not scraped** | Its robots.txt disallows all crawlers (`Disallow: /`). Not needed: the same official patch notes are published on the help center above. |
| Reddit (MK Mobile community) | **Used, as hand-picked post summaries** | Community guides and advice threads are some of the most useful information for returning players. Reddit's robots.txt blocks scraping, and its API requires approval and restricts AI use of content, so there is no automated collection. Instead I pick helpful, current posts and write short summaries in my own words, each with a link to the post and the post's date. Usernames are not included. |
| Discord | **Not used yet** | Discord's terms prohibit scraping and self-bots on every server, public or private. I am asking the community server's moderators whether selected guide channels can be summarized and credited in the same way as Reddit. It will only be added with their written permission. |

**Do:**

- Use official APIs and respect each site's robots.txt and terms.
- Rate-limit requests (one per second) and identify the scraper with a clear user agent.
- Keep the source URL and collection date with every passage, and cite sources in every answer.
- Have the bot say it doesn't know when the sources don't cover a question.
- Show how old the information is, since the game changes often. Skip community posts whose advice is out of date.
- Credit community content by linking the original post, without naming or quoting individual users.

**Don't:**

- Scrape sites that disallow it (mortalkombatmobile.com, Reddit, Discord), or use community content without permission where it is required.
- Republish scraped content wholesale. The bot summarizes and links back.
- Give advice on cheats, exploits, account sharing or anything else against the game's rules.
- Present the project as official.

### Expected outcomes

- A working chatbot that answers common player questions accurately, with source links.
- A measured comparison of keyword (TF-IDF) and embedding-based retrieval on the same test questions.
- Evidence about where RAG helps and where it fails here, for example outdated wiki pages or questions that need information from several pages at once.
- Documentation good enough for anyone to rebuild the dataset and run the bot.

### Timeline

| Dates | Work |
|---|---|
| Dec 4 | Proposal, scraper, baseline index and retrieval demo (this milestone) |
| Dec 5–9 | Official help center added (Dec 5), Reddit post summaries, embeddings and ChromaDB, Claude answer generation |
| Dec 10–13 | Test question set, evaluation, chunking and prompt tuning |
| Dec 14–16 | Streamlit chat interface |
| Dec 17–18 | Final results, README write-up, submission |

---

## 2. Initial work (milestone 1)

What exists now:

1. **`src/scrape_wiki.py`**: Collects pages from the Fandom wiki through the MediaWiki API, cleans the HTML into plain text (keeping infobox stats like "Rarity: Diamond"), and saves each page as JSON with its URL, revision ID, collection time and license.
2. **`src/build_index.py`**: Splits pages into section-based chunks and builds a TF-IDF index.
3. **`src/search.py`**: Takes a question and returns the top passages with their source links. If nothing matches well, it says so, which is the behaviour the final chatbot will build on.

### How to run

```powershell
git clone <this repo>
cd kombat-kompanion
python -m pip install -r requirements.txt

python src/scrape_wiki.py              # ~5-8 minutes (one request per second)
python src/scrape_support.py           # official help center, a few seconds
python src/build_index.py              # also indexes the hand-written summaries in sources/
python src/search.py "what are koins used for"
python src/search.py                   # interactive mode
```

Scraped data is not committed to the repo (`data/` is in `.gitignore`), so the
scraper has to be run first. To try it quickly, `python src/scrape_wiki.py --limit 40` fetches a small sample.

The Anthropic API key is only needed for `src/answer.py` (added December 6, see below). Copy
`.env.example` to `.env` and put the key there. `.env` is ignored by git.

### First results

The first full run (December 4) collected **291 wiki pages**, split into **2,044 chunks** (median 466 characters), with a vocabulary of about 40,600 terms. The scrape took about 6 minutes at one request per second.

Three spot-check questions against the TF-IDF baseline:

| Question | Top result | Verdict |
|---|---|---|
| "what are koins used for" | **Koins** page, overview section (score 0.22) | Correct. Exactly the passage a player needs. |
| "how do I get equipment" | Trivia section of one equipment card (score 0.14) | **Miss.** The Equipment page answers this, but it says "obtained", not "get". Keyword matching can't connect words with the same meaning. |
| "what is the best pizza topping" (off-topic) | Strategy sections that contain the word "best" (score 0.14) | **Should have returned nothing.** Common words push unrelated passages over the "not covered" cutoff. |

Example output:

```text
> python src/search.py "what are koins used for"

  [1] Koins > Overview   (score 0.22)
      Koins are an in-game currency used for buying all the bronze and silver characters, as
      well as certain gold characters, such as Raiden/Thunder God. Koins are also used to buy
      a few packs, Upgrades, support cards, and buy through Challenge Mode. ...
      Source: https://mortalkombatx-mobile.fandom.com/wiki/Koins
      (Fandom wiki, collected 2026-12-05)
```

**What this tells me for the rest of the project:**

1. **Keyword retrieval isn't enough.** Players ask in everyday words ("get", "best", "worth it") that don't match the wiki's wording. This supports the plan to use semantic embeddings, and the evaluation will measure how much they help.
2. **Refusal needs more than a score cutoff.** A single similarity threshold can't reliably tell "off-topic" from "on-topic but worded differently". The final version will also have Claude judge whether the retrieved passages actually answer the question.
3. **Small chunks make weak results.** Many top hits are short "Trivia" lines with little useful content. The next step is to filter or merge very small sections and tune chunk size.
4. **The wiki covers the basics well, but not "what should I do" advice.** It describes characters and items but rarely says what to prioritize. That advice will come from combining facts across pages in the LLM step, plus the patch-note and Reddit summaries, which is where most practical "spend this, skip that" advice lives. This is the main risk to watch.

### Progress after milestone 1 (December 5)

**New source: the official help center.** While looking for an explanation of the Kombat Pass, I found
that WB Games' support site for MK Mobile publishes the official patch notes, game-mode guides
(Krypt, Klash Towers, Realm Klash, Kameos, event towers) and FAQs (Kombat Pass, free Souls, Webstore).
Unlike mortalkombatmobile.com, it allows automated access, so **`src/scrape_support.py`** reads it
through its public API: **65 articles**, including every patch note up to Hotfix 7.4.1 (October 28, 2026).
This fills the gap from point 4 above: the wiki describes things, the official guides explain how
systems work and what is new.

**First hand-written summaries** are in [`sources/`](sources/README.md): one Reddit post (the current
season's event schedule) and one official FAQ with my own notes as a player. Each file records the link,
publication date and, for time-limited events, a `valid_until` date.

**Index now:** 358 documents, 2,716 chunks. `src/search.py` shows each result's source type and date,
and marks events whose `valid_until` date has passed as **ENDED**.

| Source | Documents | Chunks |
|---|---|---|
| Fandom wiki | 291 | 2,044 |
| Official help center | 65 | 666 |
| Hand-written summaries | 2 | 6 |

Same TF-IDF retriever, more questions:

| Question | Top result | Verdict |
|---|---|---|
| "is the kombat pass worth it" | Official Kombat Pass FAQs (score 0.30) | **Fixed by the new source.** The wiki had nothing on this. |
| "how do I earn free souls" | Official "How Do I Earn Free Souls" FAQ (score 0.38) | Correct. |
| "what is realm klash" | Patch notes 6.2, "Remastered Faction Wars", and the Klash Towers guide (0.28) | Correct. A newer system the wiki barely covers. |
| "how do I get equipment" | Equipment trivia, then the official Event Tower & Equipment Guide (#2) | Better: a correct passage is now in the top 3. |
| "what changed in the latest update" | 9th Anniversary article, then patch 7.0 (score 0.10) | **Miss.** Patch 7.4.1 is in the index, but keyword search has no idea what "latest" means. |
| "what events are running right now" | Old tower events from 2019–2023 | **Miss.** The current season schedule is in the index, but "right now" is about dates, not words. |

**New lesson:** questions about *time* ("latest", "right now", "this season") are common and can't be
answered by matching words. The final version needs date-aware retrieval: sort or boost results by
publication date and hide events that have ended. Every document now carries the dates needed for that.

### Progress: Claude writes the answers (December 6)

**More hand-written summaries.** `sources/reddit/` now has five Reddit summaries: the season schedule,
the 7.4 community tier list (Gold and Diamond Top 10 and S tiers so far), a free-to-play beginner guide,
the Battle Mode tower list, and Survivor score multipliers. Community numbers were checked by
recalculating them, and four arithmetic mistakes in the Survivor charts were corrected. The index now
has **362 documents and 2,758 chunks**.

**Answer generation.** **`src/answer.py`** completes the RAG loop. It retrieves the top 6 passages and
sends them to Claude (`claude-opus-5-5`, Anthropic Python SDK) with today's date and a system prompt
that requires it to:

- answer only from the passages, citing every claim as [1], [2], ...
- say it doesn't know when the passages don't cover the question, instead of answering from memory;
- label community opinion (Reddit, player notes) separately from official information;
- point out ended events and information tied to old game versions;
- answer off-topic questions with one sentence.

After the answer, it lists each cited page with its source type and link. Requests use the API's
server-side fallback, so if a safety filter declines a request, it is retried on a fallback model.

```powershell
copy .env.example .env                 # then put your Anthropic API key in .env
python src/answer.py "how do survivor multipliers stack"
python src/answer.py --show-passages "should I ascend dark raiden"   # also lists the passages used
```

First answers, same TF-IDF retriever:

| Question | What Claude did | Verdict |
|---|---|---|
| "how do survivor multipliers stack" | Multiply-and-cap-at-10x rule with worked examples, labeled as community testing | Correct, every claim cited. |
| "which gold characters are best" | Top 10 and S tier from the 7.4 tier list, noted as community opinion for the midgame | Correct. |
| "best pizza topping" | "I only help with Mortal Kombat Mobile" | Correct refusal. The score cutoff alone let this through (lesson 2 above). |
| "what events are running right now" | Said it can't tell what is running now, and flagged the 2023 patch notes it found as outdated | Honest, but the current season schedule was not retrieved. |
| "should I ascend dark raiden" | Summarized the wiki's strengths and weaknesses, but said no source rates him | Honest, but **retrieval missed** the tier list's advice not to ascend him. |

**Lesson:** Claude handles refusal, citations and dates well. The remaining errors are all retrieval
misses, so the next steps are semantic embeddings and date-aware retrieval, measured on an evaluation
question set.

### Evaluation set and TF-IDF baseline (December 6)

[`eval/questions.json`](eval/questions.json) has **37 test questions**, reviewed by the project author.
Each lists the source pages that contain the answer. They are grouped by type: plain facts, advice,
time-based ("right now", "latest"), character names, everyday wording that differs from the sources, and
two off-topic questions. **`src/evaluate.py`** runs every question through the retriever and checks
whether a correct page is among the top results:

- **Hit@3:** a correct page is in the top 3 (what `search.py` shows).
- **Hit@6:** a correct page is in the top 6 (what `answer.py` gives Claude).
- **MRR:** mean reciprocal rank of the first correct page (1.0 = always first).

```powershell
python src/evaluate.py             # one line per question plus the summary
python src/evaluate.py --misses    # only the misses
```

TF-IDF baseline, 35 answerable questions:

| Question type | Hit@3 | Hit@6 | MRR |
|---|---|---|---|
| **All** | **24/35** | **27/35** | **0.62** |
| Facts | 11/12 | 11/12 | 0.81 |
| Advice | 10/14 | 12/14 | 0.67 |
| Time-based | 1/4 | 1/4 | 0.25 |
| Character names | 0/2 | 1/2 | 0.10 |
| Different wording | 2/3 | 2/3 | 0.50 |

Keyword search handles plain fact questions well, but fails on time-based questions, on characters that
only appear inside long lists (the tier list), and on different word forms ("ascending" vs. "Ascension").
It even misses "what does bleed do", although the wiki has a Bleed page. An off-topic question about
Mortal Kombat 1 on PlayStation scored 0.23, higher than many correct answers, which confirms that a score
cutoff alone can't detect off-topic questions. These numbers are the baseline the embedding and hybrid
retrievers will be compared against.

### Semantic search with embeddings (December 6)

`src/build_index.py` now also turns every chunk into a neural embedding (a vector that captures its
meaning) with a [sentence-transformers](https://www.sbert.net/) model running locally on the CPU, so a
question can match a passage that uses different words. `src/search.py` and `src/evaluate.py` support
three retrievers:

- **tfidf:** the keyword baseline.
- **embed:** cosine similarity between the question's embedding and every chunk's embedding.
- **hybrid:** both rankings merged with reciprocal rank fusion (each chunk scores the sum of
  1 / (60 + rank) over the two lists), the standard way to combine keyword and semantic search.

**No vector database.** The proposal planned to store embeddings in ChromaDB. With about 2,800 chunks, the
embeddings are a 2,800 × 384 array (about 4 MB), and comparing a question against every chunk takes about
a millisecond. That exact search is also more accurate than the approximate search vector databases use to
stay fast on millions of items. A plain NumPy array is simpler, makes it easy to combine rankings and
filter by date, and is one dependency fewer when deploying. A vector database would only pay off at much
larger scale.

**Choosing a model.** Three models were compared on the evaluation set (Hit@6 and MRR, embed / hybrid):

| Model | Size | Embed | Hybrid |
|---|---|---|---|
| all-MiniLM-L6-v2 | 384 dimensions, ~90 MB | 31/35, 0.72 | 31/35, 0.69 |
| **bge-small-en-v1.5** | 384 dimensions, ~130 MB | 30/35, **0.80** | 29/35, 0.74 |
| bge-base-en-v1.5 | 768 dimensions, ~440 MB | 31/35, 0.80 | 31/35, 0.78 |

The differences in Hit@6 are one question out of 35, which is within noise for a set this size. bge-small
ties for the best ranking quality (MRR) at a third of bge-base's size, so it is the default.

**Results with bge-small** (`python src/evaluate.py`):

| Question type | TF-IDF | Embed | Hybrid |
|---|---|---|---|
| **All (35)** | 24 / 27 / 0.62 | **30 / 30 / 0.80** | 29 / 29 / 0.74 |
| Facts (12) | 11 / 11 / 0.81 | 12 / 12 / 0.96 | 12 / 12 / 0.92 |
| Advice (14) | 10 / 12 / 0.67 | 12 / 12 / 0.79 | 12 / 12 / 0.77 |
| Time-based (4) | 1 / 1 / 0.25 | 3 / 3 / 0.58 | 1 / 1 / 0.25 |
| Character names (2) | 0 / 1 / 0.10 | 0 / 0 / 0.00 | 1 / 1 / 0.25 |
| Different wording (3) | 2 / 2 / 0.50 | 3 / 3 / 1.00 | 3 / 3 / 0.83 |

(Each cell is Hit@3 / Hit@6 / MRR.)

**What this shows:**

1. **Embeddings fix the wording problem.** "Ascending" now finds Ascension, "get equipment" finds the
   equipment guides, and "what does bleed do" finds the Bleed page. Fact questions went from MRR 0.81 to 0.96.
2. **Embeddings even help with time questions** (3 of 4 found), because "events running right now" is close
   in meaning to a season schedule. The hybrid loses this gain: keyword matches pull in old patch notes that
   use the same words.
3. **Hybrid search was expected to win, but didn't** on this data. Its one advantage is exact character
   names, where keywords help. So the default retriever is now **embed**, and `answer.py` uses it.
4. **Character names inside long lists are still the weak spot** for every method. "Dark Raiden" is one name
   among dozens in the tier list, so the wiki's Dark Raiden page always wins. The planned fix is on the data
   side: generate a short card per character ("Dark Raiden: B tier on the Gold list; at Ascended X, C tier on
   the Diamond list; the list advises against ascending him"), which helps any retriever.

### Character cards (December 6)

With the full Gold and Diamond tier lists transcribed (172 entries), **`src/tier_cards.py`** generates
one short section per character and adds it to the tier list document at index time. Each card gives
the character's rarity, their tier on each list (including Gold characters ranked at Ascended X on the
Diamond list), the full tier order so "A tier" has a meaning, and any of the list's notes that name
them (new-character predictions, Ascension advice). The cards are built from the hand-checked summary
itself, so they never disagree with it. A summary opts in with `character_cards: yes` in its front
matter. This adds 166 cards.

| Retriever | Before cards | After cards |
|---|---|---|
| TF-IDF | 27/35, MRR 0.62 | 28/35, MRR 0.65 |
| **Embed (default)** | 30/35, MRR 0.80 | **32/35, MRR 0.83** |
| Hybrid | 29/35, MRR 0.74 | 30/35, MRR 0.77 |

(Hit@6 and MRR.) Both character-name questions are now answered from the tier list with every retriever,
and no other question got worse. For "should I ascend dark raiden", Claude now answers "probably not",
citing the list's advice against it and his tier on both lists, and still mentions the niche uses the wiki
describes. The three remaining misses are "what changed in the latest update" (a date question, next on
the list), the Talent Tree order, and event tower bosses.

Only two test questions are about character names, so this confirms the fix works but says little about
how often it matters. More name questions would be needed to measure that.

**Eight more name questions, written by the project author** after the cards were built, in the way
players actually ask: nicknames ("Hanzo", "MK1 Sub", "Klassic Noob"), slang ("should I AX her?") and
comparisons ("MK1 Noob or Darkest Knight Noob?"). The test set now has 45 questions (43 answerable):

| Retriever | All 43: Hit@3 / Hit@6 / MRR | Name questions (10): Hit@3 / Hit@6 / MRR |
|---|---|---|
| TF-IDF | 32 / 34 / 0.62 | 7 / 8 / 0.51 |
| **Embed (default)** | **39 / 39 / 0.78** | 9 / 9 / 0.57 |
| Hybrid | 35 / 37 / 0.75 | 8 / 9 / **0.72** |

The embedding retriever finds the tier list for 7 of the 8 new questions, usually at rank 2 or 3 behind the
wiki page for that character, which is fine because Claude sees the top 6. Hybrid ranks name questions
best (MRR 0.72), because exact names are where keyword matching helps, but it still loses overall because of
the time questions. The one miss is **"I have Sindel, should I AX her?"**: the embedding model doesn't know
that "AX" is player slang for Ascended X, so it returns the MK11 Sindel wiki page. Keyword search ranks the
tier list first only because the summary contains the literal letters "AX". Given the wrong passages,
Claude answered honestly that it had no information about AX and asked which Sindel was meant. The next
step adds a small glossary that expands player slang (AX, FX, DK, KP, ...) in the question before searching.

### Slang glossary and date-aware retrieval (December 6)

**`src/query.py`** prepares each question before it is searched:

- **Slang glossary.** Game abbreviations are expanded, keeping the original word: "should I AX her?" is
  searched as "should I AX her? (Ascended X Ascension)". The glossary covers AX, FX, DK, KP, RK, BB, DOT,
  SP1-3 and similar terms. The first version also expanded character nicknames ("Noob" → "Noob Saibot").
  That made "Which Noob should I go for?" miss, because the general Noob Saibot wiki pages took over the
  results, so nicknames were removed. This choice was made after seeing a test result, which is worth
  keeping in mind when reading the numbers below.
- **Time detection.** Words like "latest", "right now", "current", "this season" mark a question as
  time-based, with two sub-types: about **updates** ("update", "patch", "changed") or about **events**
  ("event", "season", "running", "pass", "store", "now").

For time-based questions, **`src/search.py`** then changes the ranking:

1. **Drops ended events:** passages whose `valid_until` date has passed.
2. **Adds a recency bonus:** each passage's relevance score is scaled so the best match is 1.0, then a
   bonus of up to 0.15 is added, falling linearly from 0.15 for a source posted today to 0 for a source
   two years old. Newer sources win when relevance is close, but an old, clearly better match still wins.
   Wiki pages have no publication date and get no bonus.
3. **Always includes the right sources:** for update questions, the best passage from each of the two
   newest patch notes. For event questions, every passage of documents whose `valid_from` to `valid_until`
   range includes today (currently the Season of Assassins schedule, all three of its chunks, which fixes
   the missing-schedule problem noted earlier). At most four slots are used this way, so the best regular
   matches always fit.

Because time-based answers depend on the date, `src/evaluate.py` scores everything as of a fixed date
(December 6, 2026, when the expected answers were written). Without this, the results would change on
December 22, when the current season ends.

| Retriever | All 43: Hit@3 / Hit@6 / MRR | Time (4) | Names (10) |
|---|---|---|---|
| TF-IDF | 36 / 37 / 0.69 | 4 / 4 / 1.00 | 8 / 8 / 0.53 |
| **Embed (default)** | **41 / 41 / 0.84** | **4 / 4 / 1.00** | **10 / 10 / 0.68** |
| Hybrid | 38 / 39 / 0.82 | 3 / 3 / 0.75 | 9 / 9 / 0.75 |

Every time-based question now finds the right source at rank 1, and the Sindel "AX" question is fixed.
Answers checked with Claude:

- **"What changed in the latest update"** names Hotfix 7.4.1 (October 28) as the newest patch, summarizes
  7.4, and notes that 7.4 announced a "Season of Torment" for December that it can't confirm has started.
- **"What events are running right now"** splits the season schedule into events running now and events that
  have already ended, as of today, and points out that the Black Friday specials end in about a week.
- **"I have Sindel, should I AX her?"** answers that the tier list advises against ascending Edenian Blood
  Sindel (Low B at AX, A tier without it), and covers the MK11 Sindel case separately.

**Caveat:** the time rules were written knowing the four time questions in the test set, so their perfect
score is optimistic. New time questions written by someone else would be the fair test, as the name
questions were for the character cards.

**Five new time questions, written by the project author** without seeing the rules, in everyday wording
(including the misspelling "combat pass"): "How long do I have to get the newest character this season?",
"The newest combat pass is over when exactly?", "Are there any sales still active within the game?",
"When are the tower events active this season?" and "Are towers still active?". The time detection
recognized all five as questions about current events, and every retriever ranked the season schedule
first. Since that schedule is currently the only document about a running event, this mainly confirms that
the detection works on new phrasings; it would be a harder test with several overlapping events. Claude's
answers used the dates correctly (for example "until December 22, about 16 days from today") and said
plainly when the schedule gave no end date, as for the featured towers.

The test set now has **50 questions** (48 answerable):

| Retriever | Hit@3 / Hit@6 / MRR |
|---|---|
| TF-IDF | 41 / 42 / 0.73 |
| **Embed (default)** | **46 / 46 / 0.86** |
| Hybrid | 43 / 44 / 0.84 |

**Remaining misses (2 of 48):** the Talent Tree order and event tower bosses. In both cases the answer is a
line in the long beginner guide summary, and other pages that use the same words win.

### Web app and screenshots (December 17)

Feedback from the course instructor on the December 6 state: the project works, but it is only text in
a terminal; it could go in a visual direction, and a video would make it more visible. The final version
does both: a web app with visual results, a screenshot feature, and a demo video.

**`app.py`** is a Streamlit app with two tabs:

- **Chat.** The answer streams in as Claude writes it. Below it:
  - **Source cards**, one per cited page, colored by type (green = official, blue = wiki,
    yellow = community). Each card shows the post date and marks events that have ended.
  - **Tier badges** for every character whose tier list card is cited, showing their tier on the Gold
    and Diamond lists. They are labeled as community opinion.
  - An expandable list of all the passages Claude was given, for checking an answer.
- **Results.** The evaluation numbers from this README as charts, with a table view.

**Demo video.** On the first visit, a pop-up offers a 2-minute demo video (an unlisted YouTube video),
which plays inside the pop-up. Visitors can skip it, and a sidebar button opens it again later. The link
is set in `DEMO_VIDEO_URL` at the top of `app.py`; while it is empty, the pop-up and the button are
hidden.

**Screenshots.** A player can attach a screenshot from the game and ask about it. Examples: their
character collection ("which of these should I invest in?"), the Survivor bonus screen, the Krypt, or
tower rewards. This takes two steps, so the advice still comes from the sources and not from Claude's
memory of the game:

1. Claude reads the image and returns structured JSON with three things:
   - what screen it shows, including the game mode;
   - the character names it can read (it is told not to guess names from the artwork);
   - up to 8 facts printed on the screen, such as bonuses, requirements or rewards. It leaves out the
     player's name and currency balances.
2. Three sets of passages are combined:
   - the passages for the question;
   - passages found by searching for what the screen shows;
   - the tier list card for each name: an exact match if one exists, otherwise the closest card found
     by search.

   Claude then answers with the screenshot and all of these passages. If a card's name differs from the
   screenshot's, Claude is told to say which card it used.

**Tests on real screenshots.** The project author supplied 31 screenshots from their own game. Five were
tested:

| Screenshot | What was read | What the search found |
|---|---|---|
| Character collection, 18 characters | All 18 names correct | All 18 tier list cards, exact name matches |
| Survivor featured characters | Nightwolf x3.0–5.0 and Elder God class x1.6 bonuses, reward ranges | The Survivor multiplier summary, Nightwolf's card, the season schedule |
| Krypt, Hard difficulty | Recommended Fusion VII (Gold) / V (Diamond), Hearts bonus maxed | The official Krypt guide and the beginner guide's Krypt section |
| Earthrealm Tower rewards | All 4 reward characters | Their 4 tier list cards, plus the official event tower guides |
| Talents (Offense tree) | Talent names and which are mastered | Talent pages, but **not** the beginner guide's Talent Tree order (the same retrieval miss as in the evaluation) |

Three of the full answers were read through: collection, Survivor and Krypt. In those three:

- **Collection:** every character was grouped by tier, and the advice against ascending Dark Raiden and
  Klassic Noob Saibot was repeated.
- **Collection, from the image:** it used details from the screenshot correctly, for example that
  Klassic Smoke (Top 10 tier) is only at Fusion I and that Hanzo Hasashi Scorpion is only level 26.
- **Survivor:** it explained why every team slot should hold a bonus character, using the community
  score table. It said plainly that it has no list of Elder God class characters.

Earlier, a made-up name ("MK11 Hanzo") was matched to the closest card, Hanzo Hasashi Scorpion. That is
why Claude must name the card it used.

**Cost limits.** Each question costs a few cents. A browser session can ask at most 25 questions.
Screenshots are shrunk to at most 1,568 pixels on the long side before sending, which is the size Claude
works at anyway.

```powershell
python -m pip install -r requirements.txt
streamlit run app.py                   # opens http://localhost:8501
```

The app needs the index (see "How to run") and the API key in `.env`. It is not hosted online. The
scraped data is not in the repository, so a hosted copy would first have to rebuild the index.

### Holiday events schedule (December 17)

A new summary covers the official holiday events graphic posted on r/mkxmobile on December 11. It runs
from December 9, 2026 to January 13, 2027, and includes:

- the **Season of Torment** Kombat Pass, starting December 23;
- the login calendar;
- Krypt bonuses;
- featured towers;
- store offers.

The graphic gives only start dates for the towers. Their end dates (January 6 and 13) and the pass
character (Tormented Soul Spawn) come from the project author's game and are marked as player notes.

This is the first time **two events overlap**: the Season of Assassins and the holiday events are both
running today. That exposed a problem in the date-aware search. For "now" questions it pins the passages
of running events, at most 4 of the 6. Until now they were pinned in file order, so the Season of
Assassins filled most of those places. For "Are towers still active?" only one holiday passage got in, and
not the one about towers.

Now each running event first gets its best-matching passage, and the remaining places go by relevance.
After the fix, that question gets all three holiday passages, including the tower end dates. The
evaluation is unchanged (46/48, MRR 0.86). It is scored as of December 6, before this schedule existed, so
it shows nothing broke but doesn't test the new source.

Asked "What events are running right now?" in the app on December 17, Claude answered with four groups,
each item with its dates and a citation:

1. **Running now,** for each schedule: the Season of Assassins until December 22, and the holiday events.
2. **Starting soon:** the Season of Torment and the Tower of Time on December 23.
3. **Already ended:** for example Black Friday.
4. **Ending today:** Bo' Rai Cho's Holiday Bundle.

It also pointed out that the Black Dragon towers have no end date in its sources.

---

## 3. Results and conclusions

### What was built

A working RAG chatbot for Mortal Kombat Mobile:

- **Sources:** 363 documents and 2,935 passages:
  - the Fandom wiki (291 pages);
  - the official help center (65 articles, including every patch note up to Hotfix 7.4.1);
  - 7 hand-written summaries of community posts and an official FAQ, including the full 7.4 community
    tier list.
- **Pipeline:** retrieval with neural embeddings, plus the slang glossary and date-aware ranking. Claude
  then answers only from the retrieved passages, with citations.
- **Interfaces:** a command line (`src/answer.py`) and a web app (`app.py`). The web app has source
  cards, tier badges and screenshot input.

### Retrieval results

On the final test set of 50 questions (48 answerable), the default embedding retriever finds a correct
source in the top 6 for **46 of 48** questions, with MRR **0.86**:

| Question type | TF-IDF | **Embed (default)** | Hybrid |
|---|---|---|---|
| **All (48)** | 41 / 42 / 0.73 | **46 / 46 / 0.86** | 43 / 44 / 0.84 |
| Facts (12) | 11 / 11 / 0.81 | 12 / 12 / 0.96 | 12 / 12 / 0.92 |
| Advice (14) | 11 / 12 / 0.67 | 12 / 12 / 0.79 | 11 / 12 / 0.76 |
| Time-based (9) | 9 / 9 / 1.00 | 9 / 9 / 1.00 | 8 / 8 / 0.89 |
| Character names (10) | 8 / 8 / 0.53 | 10 / 10 / 0.68 | 9 / 9 / 0.75 |
| Different wording (3) | 2 / 2 / 0.50 | 3 / 3 / 1.00 | 3 / 3 / 1.00 |

(Each cell is Hit@3 / Hit@6 / MRR, scored as of December 6, 2026.)

How it got there. Hit@6 is shown with the size of the test set at each step, since harder questions were
added along the way:

| Step | Hit@6 | MRR |
|---|---|---|
| TF-IDF keyword baseline | 27 / 35 | 0.62 |
| Neural embeddings (bge-small) | 30 / 35 | 0.80 |
| Character cards from the tier list | 32 / 35 | 0.83 |
| + 8 name questions written by the project author | 39 / 43 | 0.78 |
| Slang glossary and date-aware retrieval | 41 / 43 | 0.84 |
| + 5 time questions written by the project author | 46 / 48 | 0.86 |

### Answer quality

Answers were checked by hand against their sources rather than with an automatic score. That covers about
fifteen questions across all types, plus the demo questions in the web app. In every answer checked:

- each claim was cited;
- community opinion was labeled as such;
- off-topic questions got one sentence;
- ended events were marked as ended.

When retrieval missed, Claude said it didn't have the information instead of answering from memory, for
example on "should I ascend Dark Raiden" before the character cards existed. So **the errors that remain
come from retrieval, not generation**, which is why most of the project's effort went into retrieval. A
systematic answer-level evaluation, with a correctness label for every test question, is the main
measurement still missing.

### Conclusions

1. **Data work beat model work.** The two biggest gains came from the data, not from a better model:
   - generating one card per character from the tier list fixed every name question;
   - adding dates to every source made "right now" and "latest" answerable.

   Switching embedding models changed results by about one question out of 35.
2. **Embeddings fix wording, not time.** Neural embeddings solved the vocabulary gap ("get" vs.
   "obtained", "ascending" vs. "Ascension"). But no retriever knows what day it is. Time questions needed
   explicit rules: dates on every source, a recency bonus, and dropping events that have ended.
3. **Hybrid search was not worth it here.** It ranks exact character names best, but loses overall
   because keyword matches pull in old patch notes. A plain NumPy array was enough instead of a vector
   database at this size (about 2,900 passages, searched in about a millisecond).
4. **Grounding makes "I don't know" possible.** Because Claude answers only from numbered passages, it
   can say when the sources don't cover a question. A score cutoff alone could not tell off-topic
   questions apart from on-topic ones worded differently.
5. **Test questions from someone other than the builder matter.** The questions written by the project
   author after a feature was built caught problems the original questions didn't. One example is the
   nickname expansion, which made "Which Noob should I go for?" miss.

### Limitations

- **The test set is small**, and two of its feature checks were written knowing the questions (noted in
  Section 2). A one-question difference is within noise.
- **The information ages.** The tier list is for update 7.4, and the newest event schedule ends January 13,
  2027. After that, answers about current events will correctly say the schedules have ended, but will
  have nothing newer until new sources are added. Refreshing the wiki and help center is one command each.
  The community summaries are written by hand.
- **Community content is hand-picked** from Reddit (6 summaries). Discord was not used, because written
  permission from the server's moderators would be needed first.
- **Each question is answered on its own**; follow-up questions don't see the earlier conversation.
- **Screenshot reading** was tested on five real screenshots, not measured on a labeled set. It can only
  advise on characters that are on the tier list, and screens about topics the sources don't cover (such
  as daily trials) get only general answers.

### Future work

- An answer-level evaluation: label each test answer as correct, partly correct or wrong, and track
  whether off-topic and uncovered questions are refused.
- Transcribe the equipment tier lists into cards, the same way as the characters.
- A scheduled refresh of the wiki and help center, and a warning in the app when the newest source is
  older than a month.
- Hosting the app online, with the index built at startup and the API key kept in the host's secrets.

### Reflection

**The hardest part.** Honestly the hardest part initially was coming up with the idea. I bounced around with a few different topics in mind before settling on this as I figured, hey, I made an AI chatbot once for a project, why not do one that could be more than just a chatbot, but one that can actually be helpful and be used by others. Once that part was over, the hardest part after became where to pull the data from, because I looked at a wide range of sources, the wiki, Reddit, Discord, everywhere and anywhere, but a lot of those have strict rules about what you can and cannot do with it, especially Discord. After that it was just accepting the fact that I had to work with what I had and to make the most of it. And that's what I ended up doing.

**What surprised me.** The biggest surprise was that a better model didn't hold up as well as having better data. Now granted, while yes it does seem kind of self-explanatory, I was also under the impression that making the model better would, not necessarily replace the better data, but rather fill in the gaps. Not to mention that I also had this wonderful idea pop into my head about the fact that I actually have the game and actually play it, and thus I can do more than just rely on the wiki and Reddit.

**What I would do differently, and what's next.** Honestly, not so much differently, but this isn't the original vision I had for this app, but with the tight time constraint this was the next best thing. Next I want to make an actual full-fledged helper, with different tabs, categories, gameplay videos, just an all-in-one app that anyone could use, whether they're a completely brand new player, a returning one, or even in between.

## Credits

Game information: [Mortal Kombat Mobile Fandom wiki](https://mortalkombatx-mobile.fandom.com/) contributors, licensed
[CC BY-SA](https://www.fandom.com/licensing); official articles from the
[Mortal Kombat Games Support](https://mortalkombatgamessupport.wbgames.com/hc/en-us/categories/360000121408-Mortal-Kombat-Mobile)
help center (WB Games), summarized and linked; community posts from r/mkxmobile, summarized and linked. Mortal Kombat is a trademark of Warner Bros. Entertainment Inc.
