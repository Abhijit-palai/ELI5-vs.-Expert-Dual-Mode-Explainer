import sys
from pathlib import Path
import streamlit as st
from langchain_core.runnables import RunnableParallel
from langchain_core.messages import HumanMessage, AIMessage

# Point directly to the sibling folder containing model.py and prompts.py
CORE_DIR = Path(__file__).resolve().parent.parent / "chat_console"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from model import model, parser
from prompts import eli5_prompt, expert_prompt

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="ELI5 vs. Expert | Dual-Mode Concept Explainer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM STYLING ---
st.markdown(
    """
    <style>
    /* Clean header styling */
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 1.75rem 2rem;
        border-radius: 14px;
        border: 1px solid #334155;
        margin-bottom: 1.5rem;
        color: #f8fafc;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        color: #94a3b8;
        font-size: 0.98rem;
    }

    /* Persona Badges */
    .badge-eli5 {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .badge-expert {
        display: inline-block;
        background-color: rgba(99, 102, 241, 0.15);
        color: #818cf8;
        border: 1px solid rgba(99, 102, 241, 0.4);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }

    /* Topic Divider Pill */
    .topic-banner {
        background-color: rgba(148, 163, 184, 0.1);
        border-left: 4px solid #38bdf8;
        padding: 0.6rem 1rem;
        border-radius: 6px;
        margin: 1.2rem 0 0.8rem 0;
        font-weight: 600;
        font-size: 1.05rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- LANGCHAIN PARALLEL CHAIN ---
@st.cache_resource
def get_chain():
    return RunnableParallel(
        eli5=eli5_prompt | model | parser,
        expert=expert_prompt | model | parser,
    )

parallel_chain = get_chain()

# --- SESSION STATE FOR HISTORY & MEMORY ---
if "history" not in st.session_state:
    st.session_state.history = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### ⚡ Quick-Try Topics")
    st.caption("Click any topic below to compare both perspectives instantly:")

    sample_topics = [
        "DNS (Domain Name System)",
        "Gradient Descent",
        "Inflation & Interest Rates",
        "Docker Containers",
        "Public-Key Cryptography",
    ]
    selected_sample = None
    for sample in sample_topics:
        if st.button(sample, use_container_width=True):
            selected_sample = sample

    st.divider()
    st.markdown("### 🧩 Pipeline Architecture")
    st.markdown(
        """
- **Memory:** `MessagesPlaceholder`
- **Execution:** `RunnableParallel`
- **Branch A:** Intuitive Analogy (`ELI5`)
- **Branch B:** Technical Deep-Dive (`Expert`)
        """
    )

    if st.session_state.history:
        st.divider()
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.session_state.chat_messages = []
            st.rerun()

# --- HERO HEADER ---
st.markdown(
    """
    <div class="main-header">
        <h1>⚡ ELI5 vs. Expert — Dual-Mode Concept Explainer</h1>
        <p>Understand any concept at two depths simultaneously: intuitive everyday analogies side-by-side with senior-level technical architecture.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- BOTTOM CHAT INPUT ---
user_topic = st.chat_input("Ask any concept or follow-up question (e.g., Kubernetes, Neural Networks, Blockchain)...")
active_topic = selected_sample or user_topic

# --- RUN CHAIN ON NEW INPUT ---
if active_topic:
    clean_topic = active_topic.strip()
    if clean_topic:
        with st.spinner(f"Running parallel LangChain branches for **{clean_topic}**..."):
            try:
                result = parallel_chain.invoke({
                    "content": clean_topic,
                    "chat_messages": st.session_state.chat_messages,
                })

                # Save UI card turn
                st.session_state.history.append(
                    {
                        "topic": clean_topic,
                        "eli5": result["eli5"],
                        "expert": result["expert"],
                    }
                )

                # Update LangChain MessagesPlaceholder history
                st.session_state.chat_messages.append(HumanMessage(content=clean_topic))
                st.session_state.chat_messages.append(AIMessage(content=result["expert"]))

            except Exception as e:
                st.error(f"Execution failed: {e}")

# --- RENDER CONVERSATION HISTORY ---
if not st.session_state.history:
    # Empty state preview cards
    col_left, col_right = st.columns(2, gap="large", border=True)
    with col_left:
        st.markdown('<span class="badge-eli5">🧸 ELI5 MODE • INTUITIVE</span>', unsafe_allow_html=True)
        st.markdown("#### Simple & Analogy-Driven")
        st.caption(
            "Strips away jargon and uses everyday real-world comparisons so anyone can grasp the core intuition in seconds."
        )
    with col_right:
        st.markdown('<span class="badge-expert">🎓 EXPERT MODE • TECHNICAL</span>', unsafe_allow_html=True)
        st.markdown("#### Rigorous & Engineering-Grade")
        st.caption(
            "Breaks down underlying mechanisms, trade-offs, protocols, and precise terminology for practitioners."
        )
else:
    for idx, turn in enumerate(st.session_state.history):
        # User query header bar
        st.markdown(
            f'<div class="topic-banner">🔍 Concept #{idx + 1}: {turn["topic"]}</div>',
            unsafe_allow_html=True,
        )

        # Differentiated side-by-side bordered columns
        col_eli5, col_expert = st.columns(2, gap="large", border=True)

        with col_eli5:
            st.markdown('<span class="badge-eli5">🧸 ELI5 • ANALOGY & INTUITION</span>', unsafe_allow_html=True)
            st.markdown(turn["eli5"])

        with col_expert:
            st.markdown('<span class="badge-expert">🎓 EXPERT • TECHNICAL DEEP-DIVE</span>', unsafe_allow_html=True)
            st.markdown(turn["expert"])