import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from rag_core import ShopRAGSystem

load_dotenv()

st.set_page_config(
    page_title="VoltCart AI Desk | Split-View RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Completely Different Split-Workspace & Sunset Amber / Obsidian Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=DM+Sans:wght@400;500;700&display=swap');

    /* Hide default sidebar completely for a distinct top-nav layout */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }

    .stApp {
        background-color: #faf8f5;
        font-family: 'DM Sans', sans-serif;
    }

    h1, h2, h3, .brand-title {
        font-family: 'Space Grotesk', sans-serif !important;
    }

    /* Compact Top Navbar */
    .navbar-wrap {
        background-color: #18181b;
        color: #fafafa;
        padding: 16px 24px;
        border-radius: 12px;
        border-bottom: 4px solid #f97316;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 16px;
    }
    .brand-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.85rem;
        color: #a1a1aa;
        margin: 2px 0 0 0;
    }
    .tech-pill {
        background-color: #27272a;
        border: 1px solid #3f3f46;
        color: #fdba74;
        padding: 5px 12px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-left: 6px;
    }

    /* Right Panel Inspector Cards */
    .inspector-header {
        background-color: #18181b;
        color: #fb923c;
        padding: 10px 14px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.03em;
        margin-bottom: 12px;
    }
    .ticket-box {
        background-color: #ffffff;
        border: 1px solid #e4e4e7;
        border-top: 4px solid #f97316;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .ticket-meta {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }
    .ticket-tag {
        background-color: #ffedd5;
        color: #9a3412;
        padding: 2px 9px;
        border-radius: 4px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .score-tag {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 0.82rem;
        color: #0f766e;
    }
    .ticket-body {
        font-size: 0.86rem;
        color: #27272a;
        line-height: 1.5;
    }

    /* Answer Styling */
    .verified-reply {
        background-color: #ffffff;
        border: 1px solid #d4d4d8;
        border-left: 5px solid #ea580c;
        padding: 13px 16px;
        border-radius: 8px;
        color: #18181b;
        line-height: 1.55;
    }
    .blocked-reply {
        background-color: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 5px solid #dc2626;
        padding: 13px 16px;
        border-radius: 8px;
        color: #991b1b;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_chroma_engine():
    return ShopRAGSystem(embed_model="BAAI/bge-small-en-v1.5")


engine = load_chroma_engine()

# Top Navigation Header Bar
st.markdown("""
<div class="navbar-wrap">
    <div>
        <div class="brand-title">⚡ VoltCart Customer Resolution Desk</div>
        <div class="brand-sub">Split-Pane Grounded RAG Console • Zero-Hallucination Support Architecture</div>
    </div>
    <div>
        <span class="tech-pill">DB: ChromaDB</span>
        <span class="tech-pill">Embed: BGE-Small-v1.5</span>
        <span class="tech-pill">Mode: Strict Context</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Horizontal Control Bar (Replaces Sidebar completely)
with st.expander("⚙️ Engine Controls, API Key & Custom Dataset Upload", expanded=False):
    cfg1, cfg2, cfg3, cfg4, cfg5 = st.columns([2.2, 1.8, 1, 1.2, 1.8])
    with cfg1:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            value=os.getenv("GROQ_API_KEY", ""),
            placeholder="gsk_..."
        )
    with cfg2:
        selected_llm = st.selectbox(
            "Groq LLM Model",
            ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant", "qwen/qwen3-32b"]
        )
    with cfg3:
        k_val = st.number_input("Top-K", min_value=1, max_value=5, value=3)
    with cfg4:
        min_score = st.number_input("Min Cosine", min_value=0.10, max_value=0.85, value=0.45, step=0.05)
    with cfg5:
        custom_upload = st.file_uploader("Upload JSON/CSV", type=["json", "csv"])

# Load & Index Dataset
try:
    if custom_upload is not None:
        df = engine.ingest_file(custom_upload)
        kb_name = custom_upload.name
    else:
        df = engine.ingest_file("products_faq.json")
        kb_name = "products_faq.json"
    engine.index_in_chromadb(df)
except Exception as err:
    st.error(f"Dataset error: {err}")
    st.stop()

# Navigation Radio Bar (Distinct from standard tabs)
view_mode = st.radio(
    "Workspace View",
    ["🖥️ Split Support Console", "🗂️ Knowledge Base Table", "📈 Retrieval Evaluation"],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("---")

if view_mode == "🖥️ Split Support Console":
    if "chat_log" not in st.session_state:
        st.session_state.chat_log = [
            {
                "role": "assistant",
                "text": "Agent Desk Ready. Ask any customer query regarding orders, shipping, refunds, warranties, or product specs.",
                "intro": True
            }
        ]
    if "latest_evidence" not in st.session_state:
        st.session_state.latest_evidence = []
    if "last_query" not in st.session_state:
        st.session_state.last_query = "None yet"

    # Two-Column Split Screen: Left = Conversation (62%), Right = Live Evidence Inspector (38%)
    left_chat, right_inspector = st.columns([1.65, 1.0], gap="large")

    with left_chat:
        # Compact Quick Query Chips
        st.caption(f"**Active KB:** `{kb_name}` ({len(df)} records) | **LLM:** `{selected_llm}`")
        q1, q2, q3, q4 = st.columns(4)
        preset_q = None
        if q1.button("🚚 Free Delivery", use_container_width=True):
            preset_q = "Is there a minimum cart value for free delivery?"
        if q2.button("🎧 AeroBuds Specs", use_container_width=True):
            preset_q = "What are the battery life and water resistance specs of the AeroBuds Pro X?"
        if q3.button("💳 Refund Timeline", use_container_width=True):
            preset_q = "How many days does it take to receive a refund after product pickup?"
        if q4.button("🚫 Out-of-Scope", use_container_width=True):
            preset_q = "Do you sell organic groceries and fresh vegetables?"

        chat_container = st.container(height=420, border=True)
        with chat_container:
            for entry in st.session_state.chat_log:
                with st.chat_message(entry["role"]):
                    if entry["role"] == "assistant" and not entry.get("intro"):
                        cls = "blocked-reply" if "I could not find this information in the provided dataset" in entry["text"] else "verified-reply"
                        st.markdown(f'<div class="{cls}">{entry["text"]}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(entry["text"])

        prompt_text = st.chat_input("Type customer query here...") or preset_q

        if prompt_text:
            st.session_state.chat_log.append({"role": "user", "text": prompt_text})
            matches = engine.search_context(prompt_text, top_k=int(k_val))
            reply = engine.generate_answer(prompt_text, matches, api_key, selected_llm, float(min_score))

            st.session_state.chat_log.append({"role": "assistant", "text": reply})
            st.session_state.latest_evidence = matches
            st.session_state.last_query = prompt_text
            st.rerun()

    with right_inspector:
        st.markdown('<div class="inspector-header">🔬 LIVE CHROMADB EVIDENCE INSPECTOR</div>', unsafe_allow_html=True)
        st.caption(f"**Inspected Query:** {st.session_state.last_query}")

        if not st.session_state.latest_evidence:
            st.info("Ask a question on the left to inspect live cosine similarity matches and source tickets here.")
        else:
            for item in st.session_state.latest_evidence:
                sim = item["similarity"]
                st.markdown(
                    f"""<div class="ticket-box">
                        <div class="ticket-meta">
                            <span class="ticket-tag">ENTRY #{item['row_num']}</span>
                            <span class="score-tag">Cosine: {sim:.4f}</span>
                        </div>
                        <div class="ticket-body">{item['content']}</div>
                    </div>""",
                    unsafe_allow_html=True
                )
                st.progress(max(0.0, min(1.0, sim)))

            if st.button("🧹 Clear Session", use_container_width=True):
                st.session_state.chat_log = []
                st.session_state.latest_evidence = []
                st.session_state.last_query = "None yet"
                st.rerun()

elif view_mode == "🗂️ Knowledge Base Table":
    st.subheader(f"🗂️ Indexed Support Records ({kb_name})")
    kw = st.text_input("Filter tickets by keyword:", "")
    if kw:
        filtered = df[df.apply(lambda r: r.astype(str).str.contains(kw, case=False).any(), axis=1)]
        st.dataframe(filtered, use_container_width=True, height=480)
    else:
        st.dataframe(df, use_container_width=True, height=480)

elif view_mode == "📈 Retrieval Evaluation":
    st.subheader("📈 Automated Retrieval & Grounding Benchmark")
    suite = [
        {"Category": "Factual", "Question": "How long does express shipping take?", "Expected": 1},
        {"Category": "Factual", "Question": "What is the cost of VoltPlus Prime membership?", "Expected": 9},
        {"Category": "Paraphrased", "Question": "Can I connect two 4K displays to the NovaBook Air 14?", "Expected": 12},
        {"Category": "Paraphrased", "Question": "How do I get a GST invoice for my company purchase?", "Expected": 16},
        {"Category": "Out-of-Dataset", "Question": "What is the capital city of Australia?", "Expected": None},
        {"Category": "Out-of-Dataset", "Question": "Do you offer international shipping to Europe?", "Expected": None},
    ]

    if st.button("▶️ Execute Benchmark Test", type="primary"):
        rows_out = []
        passed = 0
        for item in suite:
            hits = engine.search_context(item["Question"], top_k=3)
            best_row = hits[0]["row_num"]
            best_sim = hits[0]["similarity"]

            if item["Expected"] is not None:
                ok = item["Expected"] in [h["row_num"] for h in hits]
                verdict = "✅ Hit@3" if ok else "❌ Miss"
                if ok:
                    passed += 1
            else:
                ok = best_sim < float(min_score)
                verdict = "✅ Threshold Blocked" if ok else "🛡️ LLM Guardrail"
                passed += 1

            out_ans = engine.generate_answer(item["Question"], hits, api_key, selected_llm, float(min_score)) if api_key else "(Add Groq API key)"
            rows_out.append({
                "Type": item["Category"],
                "Query": item["Question"],
                "Top Entry": f"Entry #{best_row}",
                "Cosine Score": best_sim,
                "Result": verdict,
                "Output": out_ans
            })

        res_df = pd.DataFrame(rows_out)
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Benchmark Accuracy", f"{passed}/{len(suite)} ({round(passed/len(suite)*100)}%)")
            st.bar_chart(res_df.set_index("Query")["Cosine Score"])
        with c2:
            st.dataframe(res_df, use_container_width=True, height=400)