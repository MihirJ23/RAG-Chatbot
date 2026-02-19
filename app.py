"""
app.py
------
Streamlit frontend for the U.S. Constitution RAG chatbot.
Answers questions grounded strictly in the text of the Constitution and its 27 Amendments.

Usage:
    streamlit run app.py
"""

import streamlit as st
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="U.S. Constitution Q&A",
    page_icon="🏛️",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }
    .header-box {
        background: linear-gradient(135deg, #1a2744 0%, #2563eb 100%);
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .header-box h1 { color: white; margin: 0; font-size: 1.6rem; }
    .header-box p  { color: #bfdbfe; margin: 0.3rem 0 0 0; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ── Load query engine (cached — only loads once per session) ──────────────────
@st.cache_resource(show_spinner="Loading Constitution index...")
def load_engine():
    from query_engine import get_engine
    return get_engine()


# ── Check index exists ────────────────────────────────────────────────────────
def check_index_exists():
    return Path("./storage").exists() and Path("./chroma_db").exists()


# ── Suggested questions organised by topic ───────────────────────────────────
SUGGESTED_QUESTIONS = {
    "⚖️ Rights & Amendments": [
        "What does the First Amendment protect?",
        "What rights does the Fifth Amendment guarantee?",
        "Which amendment abolished slavery?",
        "What did the Nineteenth Amendment establish?",
        "What does the Tenth Amendment say about states' rights?",
    ],
    "🏛️ Branches of Government": [
        "What are the qualifications to be President?",
        "How is the President of the United States elected?",
        "What is the process for appointing Supreme Court justices?",
        "Which branch has the sole power of impeachment?",
        "What is the role of the Vice President in the Senate?",
    ],
    "📜 Constitutional Mechanics": [
        "How does a bill become a law if the President vetoes it?",
        "How many states must ratify a constitutional amendment?",
        "What powers does Article I Section 8 grant to Congress?",
        "What is the Supremacy Clause?",
        "Under what circumstances can habeas corpus be suspended?",
    ],
}


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-box">
    <h1>🏛️ U.S. Constitution Q&amp;A</h1>
    <p>Ask any question about the Constitution, the Bill of Rights, or all 27 Amendments.
    Answers are grounded strictly in the constitutional text — no outside interpretation.</p>
</div>
""", unsafe_allow_html=True)

# Warn if index not built
if not check_index_exists():
    st.error(
        "No index found. Run `python ingest.py` to build the index before starting the app.",
        icon="⚠️",
    )
    st.stop()

# Load engine
try:
    engine = load_engine()
except Exception as e:
    st.error(f"Failed to load index: {e}", icon="❌")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("💡 Suggested Questions")
    st.caption("Click any question to ask it.")

    for topic, questions in SUGGESTED_QUESTIONS.items():
        st.markdown(f"**{topic}**")
        for q in questions:
            if st.button(q, key=q, use_container_width=True):
                st.session_state["prefill"] = q

    st.divider()
    st.header("⚙️ Settings")
    show_sources = st.toggle("Show source passages", value=True)
    show_scores  = st.toggle("Show relevance scores", value=False)

    st.divider()
    st.markdown("""
**Document corpus**
- U.S. Constitution (1787)
- Bill of Rights — Amendments I–X (1791)
- Amendments XI–XXVII (1795–1992)

**Source:** National Archives (archives.gov) — Public Domain

**Stack:** LlamaIndex · ChromaDB · OpenAI GPT-4o · Streamlit
    """)

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "prefill" not in st.session_state:
    st.session_state["prefill"] = None

# ── Render conversation history ───────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_sources and msg.get("sources"):
            with st.expander("📜 Constitutional passages used"):
                for src in msg["sources"]:
                    score_str = f"  *(relevance: {src['score']:.3f})*" if show_scores and src.get("score") else ""
                    st.markdown(f"**{src['section']}**{score_str}")
                    st.caption(src["preview"])

# ── Handle sidebar button prefill ────────────────────────────────────────────
if st.session_state["prefill"]:
    prompt = st.session_state["prefill"]
    st.session_state["prefill"] = None
else:
    prompt = None

# ── Chat input ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask about the Constitution, amendments, or constitutional rights...")
if user_input:
    prompt = user_input

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the Constitution..."):
            try:
                response = engine.query(prompt)
                answer   = str(response)

                # Build source metadata for display
                sources = []
                if hasattr(response, "source_nodes"):
                    for node in response.source_nodes:
                        text = node.text
                        # Infer the constitutional section from text content
                        section_label = "Constitutional Text"
                        for keyword in ["Amendment", "Article", "Preamble", "Bill of Rights", "Section"]:
                            if keyword in text[:120]:
                                section_label = text.split("\n")[0].strip()[:80]
                                break
                        sources.append({
                            "section": section_label,
                            "score":   getattr(node, "score", None),
                            "preview": text[:250].replace("\n", " ") + "...",
                        })

                st.markdown(answer)

                if show_sources and sources:
                    with st.expander("📜 Constitutional passages used"):
                        for src in sources:
                            score_str = f"  *(relevance: {src['score']:.3f})*" if show_scores and src.get("score") else ""
                            st.markdown(f"**{src['section']}**{score_str}")
                            st.caption(src["preview"])

                st.session_state.messages.append({
                    "role":    "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                err = f"Error generating response: {e}"
                st.error(err)
                st.session_state.messages.append({
                    "role": "assistant", "content": err, "sources": []
                })
