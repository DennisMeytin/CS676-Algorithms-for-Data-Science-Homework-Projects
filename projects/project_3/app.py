"""Kombat Kompanion web app: ask a question (optionally with a game screenshot) and get an answer
with its sources shown as cards, plus tier badges for the characters it mentions.

Run from the project root:
    streamlit run app.py

Needs the index (src/scrape_wiki.py, src/scrape_support.py, src/build_index.py) and an Anthropic
API key, either in .env (local) or in Streamlit secrets as ANTHROPIC_API_KEY (hosted).
"""

import base64
import io
import os
import re
import sys
from datetime import date
from pathlib import Path

import altair as alt
import anthropic
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import answer  # noqa: E402
from search import load_index  # noqa: E402

MAX_QUESTIONS = 25         # per browser session, to keep API costs down if the app is shared
MAX_IMAGE_EDGE = 1568      # Claude downsizes larger images anyway; sending them smaller is faster
# Unlisted YouTube link to the demo video. While this is empty, the welcome pop-up and the sidebar
# button stay hidden.
DEMO_VIDEO_URL = "https://youtu.be/D0-cTfUxpeo"

st.set_page_config(page_title="Kombat Kompanion", page_icon="🐉", layout="centered")

# --- Look -------------------------------------------------------------------------------------------
st.markdown("""
<style>
.kk-card {border: 1px solid #383838; border-left: 4px solid var(--kk-color); border-radius: 6px;
          padding: 8px 12px; margin: 6px 0; background: #202020;}
.kk-card a {text-decoration: none;}
.kk-meta {color: #9c9c9c; font-size: 0.8rem;}
.kk-pill {display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: 0.75rem;
          font-weight: 600; color: #191919; background: var(--kk-color); margin-right: 6px;}
.kk-ended {color: #eb6263; font-weight: 600;}
.kk-badges {display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 8px 0;}
.kk-badge {border: 1px solid #383838; border-radius: 6px; padding: 6px 10px; background: #202020;}
.kk-badge b {font-size: 0.9rem;}
.kk-tier {display: inline-block; min-width: 26px; text-align: center; padding: 0 6px; margin-left: 4px;
          border-radius: 4px; font-weight: 700; font-size: 0.8rem; color: #191919; background: var(--kk-tier);}
</style>
""", unsafe_allow_html=True)

# Source types: official sources, the community wiki, and community (Reddit) summaries.
SOURCE_STYLE = {
    "official_help_center": ("Official", "#0aac23"),
    "summary_official": ("Official", "#0aac23"),
    "summary_patch_notes": ("Official", "#0aac23"),
    "fandom_wiki": ("Wiki", "#338ced"),
    "summary_reddit": ("Community", "#d28e05"),
}

# Tiers are ordered, so they share one hue, lighter = better; the tier is always written out too.
TIER_COLORS = {"Top 10": "#cce3fd", "S": "#9dc8f7", "A": "#6aabf1", "B": "#338ced", "C": "#2370cd"}
LOWEST_TIER_COLOR = "#9c9c9c"
TIER_SHORT = {"Fool's Gold": "Fool's Gold", "Unviable / No Niche": "Unviable"}
TIER_LINE = re.compile(r"^- (Gold|Diamond) list[^:\n]*?(, at Ascended X)?: \*\*(.+?) tier", re.M)


# --- Setup ------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the search index...")
def get_index() -> dict:
    return load_index()


@st.cache_resource
def get_client() -> anthropic.Anthropic:
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except FileNotFoundError:  # no secrets file: running locally
        key = None
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key
    else:
        answer.load_api_key()  # from .env
    return anthropic.Anthropic()


def prepare_image(upload) -> tuple[dict, bytes]:
    """Shrink a screenshot and encode it for the API. Returns (image block data, PNG/JPEG bytes)."""
    img = Image.open(upload)
    img.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))
    buf = io.BytesIO()
    if img.mode in ("RGBA", "P", "LA"):
        img.save(buf, format="PNG")
        media_type = "image/png"
    else:
        img.convert("RGB").save(buf, format="JPEG", quality=90)
        media_type = "image/jpeg"
    raw = buf.getvalue()
    return {"data": base64.standard_b64encode(raw).decode(), "media_type": media_type}, raw


# --- Rendering --------------------------------------------------------------------------------------
def cited_numbers(text: str, n: int) -> list[int]:
    return [i for i in range(1, n + 1) if f"[{i}]" in text]


def source_cards_html(text: str, results: list[tuple[float, dict]]) -> str:
    """One card per cited page (passages from the same page grouped), in citation order."""
    pages: dict[str, dict] = {}
    for i in cited_numbers(text, len(results)):
        c = results[i - 1][1]
        pages.setdefault(c["url"], {"nums": [], "chunk": c})["nums"].append(i)
    today = date.today().isoformat()
    cards = []
    for url, page in pages.items():
        c = page["chunk"]
        label, color = SOURCE_STYLE.get(c.get("source", ""), ("Source", "#9c9c9c"))
        meta = [f"posted {c['posted']}"] if c.get("posted") else []
        if c.get("valid_until"):
            if c["valid_until"] < today:
                meta.append(f'<span class="kk-ended">ENDED {c["valid_until"]}</span>')
            else:
                meta.append(f"runs until {c['valid_until']}")
        meta.append(f"collected {c.get('collected') or c.get('scraped_at', '')[:10]}")
        nums = "".join(f"[{n}]" for n in page["nums"])
        cards.append(
            f'<div class="kk-card" style="--kk-color:{color}">'
            f'<span class="kk-pill">{label}</span><b>{nums}</b> '
            f'<a href="{url}" target="_blank">{c["title"]}</a>'
            f'<div class="kk-meta">{" · ".join(meta)}</div></div>'
        )
    return "".join(cards)


def tier_badges_html(text: str, results: list[tuple[float, dict]]) -> str:
    """A badge for each character card the answer cites: its tier on the Gold and Diamond lists."""
    badges = []
    for i in cited_numbers(text, len(results)):
        c = results[i - 1][1]
        if not c["section"].endswith(answer.CARD_SUFFIX):
            continue
        name = c["section"][: -len(answer.CARD_SUFFIX)]
        tiers = []
        for list_name, ax, tier in TIER_LINE.findall(c["text"]):
            tier = re.sub(r"\s*\(the lowest\)$", "", tier)
            color = TIER_COLORS.get(tier, LOWEST_TIER_COLOR)
            where = f"{list_name} (AX)" if ax else list_name
            ink = "#ffffff" if tier == "C" else "#191919"  # keep the letter readable on the darkest step
            tiers.append(f'{where}<span class="kk-tier" style="--kk-tier:{color};color:{ink}">'
                         f'{TIER_SHORT.get(tier, tier)}</span>')
        if tiers:
            badges.append(f'<div class="kk-badge"><b>{name}</b><br>{" &nbsp; ".join(tiers)}</div>')
    if not badges:
        return ""
    return ('<div class="kk-meta">Community tier list, update 7.4 (opinion, not official)</div>'
            f'<div class="kk-badges">{"".join(badges)}</div>')


def show_extras(msg: dict) -> None:
    """Tier badges, source cards and the passages behind an answer."""
    text, results = msg["content"], msg.get("results", [])
    if msg.get("screen"):
        names = ", ".join(msg["screen"]["characters"]) or "none"
        details = "; ".join(msg["screen"].get("details", []))
        st.caption(f"Screenshot read as: {msg['screen']['screen']} Characters found: {names}."
                   + (f" Details: {details}." if details else ""))
    badges = tier_badges_html(text, results)
    if badges:
        st.markdown(badges, unsafe_allow_html=True)
    cards = source_cards_html(text, results)
    if cards:
        st.markdown("**Sources**")
        st.markdown(cards, unsafe_allow_html=True)
    if results:
        with st.expander(f"All {len(results)} passages given to Claude"):
            for i, (score, c) in enumerate(results, 1):
                st.markdown(f"**[{i}] {c['title']} › {c['section']}** (score {score:.2f})")
                st.caption(c["text"].split("\n", 1)[-1].strip()[:600])


# --- Results tab ------------------------------------------------------------------------------------
PROGRESS = pd.DataFrame([
    ("1. Keyword search (TF-IDF)", 27, 35),
    ("2. Neural embeddings", 30, 35),
    ("3. Character cards", 32, 35),
    ("4. + 8 name questions", 39, 43),
    ("5. Slang + date handling", 41, 43),
    ("6. + 5 time questions", 46, 48),
], columns=["Step", "Found", "Questions"])
METHODS = pd.DataFrame([
    ("Keyword (TF-IDF)", 41, 42, 0.73),
    ("Embeddings", 46, 46, 0.86),
    ("Hybrid", 43, 44, 0.84),
], columns=["Retriever", "Hit@3", "Hit@6", "MRR"])
BAR = "#338ced"


def bar_chart(df: pd.DataFrame, x: str, y: str, label: str, tooltip: list, x_title: str,
              domain=(0, 100)) -> alt.Chart:
    base = alt.Chart(df).encode(
        x=alt.X(x, scale=alt.Scale(domain=domain), title=x_title,
                axis=alt.Axis(grid=True, gridOpacity=0.15, titleFontWeight="normal", titleColor="#9c9c9c")),
        y=alt.Y(y, sort=None, title=None, axis=alt.Axis(labelLimit=260)),
    )
    bars = base.mark_bar(color=BAR, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=18).encode(tooltip=tooltip)
    text = base.mark_text(align="left", dx=6, color="#efefef").encode(text=label)
    # A fixed width: a chart sized to its container draws blank when it loads in a hidden tab.
    return (bars + text).properties(width=440, height=alt.Step(30))


def results_tab() -> None:
    st.subheader("How well does the search work?")
    st.write("Every answer depends on finding the right passage first, so I tested the search on a fixed set "
             "of 50 questions (48 that the sources can answer, plus 2 off-topic ones). **Hit@6** is how often "
             "a passage that answers the question is among the 6 passages Claude gets.")
    progress = PROGRESS.assign(Percent=lambda d: (100 * d.Found / d.Questions).round(0),
                               Label=lambda d: d.Found.astype(str) + " of " + d.Questions.astype(str))
    st.markdown("**Hit@6 at each step of the project**")
    st.altair_chart(bar_chart(progress, "Percent:Q", "Step:N", "Label:N",
                              ["Step", "Label", alt.Tooltip("Percent:Q", title="Percent")],
                              "% of answerable questions"))
    st.caption("Steps 4 and 6 added harder questions, so the number of questions grows from 35 to 48.")

    st.markdown("**The three retrievers on the final question set (Hit@6, out of 48)**")
    methods = METHODS.assign(Label=lambda d: d["Hit@6"].astype(str) + " of 48 · MRR " + d.MRR.map("{:.2f}".format))
    st.altair_chart(bar_chart(methods, "Hit@6:Q", "Retriever:N", "Label:N",
                              ["Retriever", "Hit@3", "Hit@6", "MRR"],
                              "questions found (of 48)", domain=(0, 48)))
    st.caption("MRR rewards ranking the right passage first (1.0 = always first).")
    with st.expander("The numbers as a table"):
        st.dataframe(PROGRESS, hide_index=True)
        st.dataframe(METHODS, hide_index=True)


# --- Chat tab ---------------------------------------------------------------------------------------
EXAMPLES = [
    "Should I ascend Dark Raiden?",
    "What events are running right now?",
    "Which Noob Saibot should I go for?",
    "How do Survivor multipliers work?",
]


def chat_tab() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("asked", 0)

    if not st.session_state.messages:
        st.markdown("Ask about characters, equipment, events or currencies in **Mortal Kombat Mobile**. "
                    "Every answer cites its sources. You can also attach a screenshot from the game, "
                    "like your roster or a pack offer.")
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLES):
            if cols[i % 2].button(q, use_container_width=True):
                st.session_state.pending = q
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🐉" if msg["role"] == "assistant" else None):
            if msg.get("image"):
                st.image(msg["image"], width=280)
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                show_extras(msg)

    upload = st.file_uploader("Attach a screenshot (optional)", type=["png", "jpg", "jpeg", "webp"],
                              key=f"upload_{st.session_state.asked}")
    question = st.chat_input("Ask Kombat Kompanion...") or st.session_state.pop("pending", None)
    if not question:
        return
    if st.session_state.asked >= MAX_QUESTIONS:
        st.warning(f"This demo answers up to {MAX_QUESTIONS} questions per session.")
        return
    st.session_state.asked += 1

    image, image_bytes = prepare_image(upload) if upload else (None, None)
    st.session_state.messages.append({"role": "user", "content": question, "image": image_bytes})
    with st.chat_message("user"):
        if image_bytes:
            st.image(image_bytes, width=280)
        st.markdown(question)

    with st.chat_message("assistant", avatar="🐉"):
        msg = {"role": "assistant", "content": "", "results": []}
        try:
            client, index = get_client(), get_index()
            screen = None
            if image:
                with st.spinner("Reading the screenshot..."):
                    screen = answer.read_screenshot(client, image)
            with st.spinner("Searching the sources..."):
                results = answer.gather_passages(index, question, screen)
            text = st.write_stream(answer.stream_answer(client, question, results, image, screen))
            msg.update(content=text, results=results, screen=screen)
            show_extras(msg)
        except SystemExit as e:  # no API key
            msg["content"] = str(e)
            st.error(msg["content"])
        except anthropic.AuthenticationError:
            msg["content"] = "The API key was rejected."
            st.error(msg["content"])
        except anthropic.RateLimitError:
            msg["content"] = "Rate limited by the API. Wait a moment and try again."
            st.error(msg["content"])
        except anthropic.APIStatusError as e:
            msg["content"] = f"API error ({e.status_code}): {e.message}"
            st.error(msg["content"])
        except anthropic.APIConnectionError:
            msg["content"] = "Couldn't reach the API. Check the internet connection."
            st.error(msg["content"])
        st.session_state.messages.append(msg)
    st.rerun()  # clears the uploader for the next question


# --- Demo video -------------------------------------------------------------------------------------
@st.dialog("Welcome to Kombat Kompanion", width="large")
def demo_dialog() -> None:
    """Offers the demo video on the first visit; plays it right away when opened from the sidebar."""
    if st.session_state.get("play_demo"):
        st.video(DEMO_VIDEO_URL)
        if st.button("Close"):
            st.session_state.play_demo = False
            st.rerun()
        return
    st.write("New here? This 2-minute video shows how Kombat Kompanion works: asking questions, "
             "reading the sources, and getting advice from a game screenshot.")
    watch, skip = st.columns(2)
    if watch.button("▶ Watch the video", type="primary", use_container_width=True):
        st.session_state.play_demo = True
        st.rerun(scope="fragment")  # redraw just the pop-up, now with the video
    if skip.button("Skip", use_container_width=True):
        st.rerun()


# --- Page -------------------------------------------------------------------------------------------
st.title("🐉 Kombat Kompanion")
st.caption("A study project for CS676: answers about Mortal Kombat Mobile from the official help center, "
           "the Fandom wiki and community guides, with sources. Not affiliated with the game's publisher.")

with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "Kombat Kompanion searches about **2,900 passages** from:\n"
        "- the official help center and FAQ\n"
        "- the Mortal Kombat Fandom wiki\n"
        "- hand-written summaries of community guides and the 7.4 tier list\n\n"
        "Claude then writes an answer **only from the passages it is given**, and says so when they "
        "don't cover the question.\n\n"
        "Each question is answered on its own; it doesn't remember earlier questions."
    )
    st.markdown("**Source colors**")
    for label, color in [("Official", "#0aac23"), ("Wiki", "#338ced"), ("Community", "#d28e05")]:
        st.markdown(f'<span class="kk-pill" style="--kk-color:{color}">{label}</span>', unsafe_allow_html=True)
    st.caption(f"Questions this session: {st.session_state.get('asked', 0)} of {MAX_QUESTIONS}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if DEMO_VIDEO_URL and st.button("▶ Watch the demo video"):
        st.session_state.play_demo = True
        demo_dialog()

if DEMO_VIDEO_URL and not st.session_state.get("welcomed"):
    st.session_state.welcomed = True  # offer the video once per visit
    demo_dialog()

chat, results = st.tabs(["Chat", "Results"])
with chat:
    chat_tab()
with results:
    results_tab()
