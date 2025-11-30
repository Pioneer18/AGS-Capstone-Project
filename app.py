import streamlit as st

from insightforge.data import load_sales_data
from insightforge.analytics import compute_sales_stats
from insightforge.retriever import PandasStatsRetriever
from insightforge.kb import build_or_load_kb
from insightforge.rag_chain import build_rag_chain
from insightforge import viz
from insightforge.eval import build_eval_chain, load_examples, run_evaluation

st.set_page_config(page_title="InsightForge BI Assistant", layout="wide")

@st.cache_data
def _load_stats():
    df = load_sales_data()
    stats = compute_sales_stats(df)
    return df, stats

@st.cache_resource
def _load_chain(stats, df):
    stats_ret = PandasStatsRetriever(stats)
    kb = build_or_load_kb()
    kb_ret = kb.as_retriever(search_kwargs={"k": 4})
    return build_rag_chain(stats_ret, kb_ret, df)

df, stats = _load_stats()
rag = _load_chain(stats, df)

st.title("📊 InsightForge — AI Business Intelligence Assistant")

tabs = st.tabs(["Assistant", "Dashboards", "Evaluation"])

# ---------------- Assistant tab ----------------
with tabs[0]:
    st.subheader("Ask InsightForge")
    if "chat" not in st.session_state:
        st.session_state.chat = []

    user_q = st.text_input("Your question about sales, products, regions, customers, or forecasts:")

    if st.button("Analyze") and user_q.strip():
        answer = rag(user_q, session_id="streamlit")
        st.session_state.chat.append(("You", user_q))
        st.session_state.chat.append(("InsightForge", answer))

    for role, msg in st.session_state.chat:
        st.markdown(f"**{role}:** {msg}")

    st.caption("Tip: ask forecasting questions like “forecast next 30 days sales”")

# ---------------- Dashboards tab ----------------
with tabs[1]:
    left, right = st.columns([1, 2])

    with left:
        st.subheader("Dataset Overview")
        st.write(stats.overall)

    with right:
        st.subheader("Quick Charts")
        st.plotly_chart(viz.sales_trend_chart(stats.by_year), use_container_width=True)
        st.plotly_chart(viz.product_bar_chart(stats.by_product), use_container_width=True)
        st.plotly_chart(viz.region_bar_chart(stats.by_region), use_container_width=True)
        st.plotly_chart(viz.satisfaction_product_chart(stats.satisfaction_by_product), use_container_width=True)
        st.plotly_chart(viz.satisfaction_region_chart(stats.satisfaction_by_region), use_container_width=True)

# ---------------- Evaluation tab ----------------
with tabs[2]:
    st.subheader("LLMOps — QAEvalChain")
    st.write("Runs a small gold set to score grounding + usefulness.")

    if st.button("Run Evaluation"):
        eval_chain = build_eval_chain()
        examples = load_examples()
        results = run_evaluation(eval_chain, rag, examples)

        st.success("Evaluation complete.")
        for r in results:
            with st.expander(r["query"]):
                st.markdown("**Answer:**")
                st.write(r["answer"])
                st.markdown("**Reference expectation:**")
                st.write(r["reference"])
                st.markdown("**Grade:**")
                st.write(r["grade"])
