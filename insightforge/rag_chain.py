from typing import Dict

from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from .config import OPENAI_MODEL, OPENAI_API_KEY
from .prompts import make_analysis_prompt, make_recommend_prompt
from .forecast import forecast_sales


def build_rag_chain(stats_retriever, kb_retriever, df):
    llm = ChatOpenAI(
        model=OPENAI_MODEL,
        openai_api_key=OPENAI_API_KEY,
        temperature=0.2
    )

    analysis_prompt = make_analysis_prompt()
    recommend_prompt = make_recommend_prompt()

    # ---- Memory store ----
    store: Dict[str, InMemoryChatMessageHistory] = {}

    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    # ---- Retrieval helpers ----
    def fetch_stats(q):
        docs = stats_retriever.get_relevant_documents(q)
        return "\n\n".join(d.page_content for d in docs)

    def fetch_kb(q):
        # LangChain v1 retrievers are Runnables => use invoke()
        if hasattr(kb_retriever, "invoke"):
            docs = kb_retriever.invoke(q)
        else:
            docs = kb_retriever.get_relevant_documents(q)

        # docs might be a list[Document] or dict-like depending on retriever
        if isinstance(docs, dict) and "documents" in docs:
            docs = docs["documents"]

        return "\n\n".join(d.page_content for d in docs[:4])

    # ---- Optional forecasting tool injection ----
    def maybe_forecast(q: str) -> str:
        ql = q.lower()
        if any(k in ql for k in ["forecast", "predict", "projection", "next", "future"]):
            horizon = 30
            # tiny heuristic for horizon parsing
            for token in ql.split():
                if token.isdigit():
                    horizon = int(token)
                    break
            fc = forecast_sales(df, horizon_days=horizon, use_arima=False)
            return fc.forecast_df.to_markdown(index=False) + f"\nNotes: {fc.notes}"
        return ""

    # ---- Step 1: Analysis chain ----
    analysis_chain = (
        {
            "question": RunnablePassthrough(),
            "stats_context": RunnableLambda(fetch_stats),
            "kb_context": RunnableLambda(fetch_kb),
            "history": RunnableLambda(lambda _: ""),
        }
        | analysis_prompt
        | llm
        | StrOutputParser()
    )

    # ---- Step 2: Recommendation chain ----
    recommend_chain = (
        {
            "analysis": RunnablePassthrough(),
        }
        | recommend_prompt
        | llm
        | StrOutputParser()
    )

    # ---- Compose ----
    def full_chain(question: str) -> str:
        analysis = analysis_chain.invoke(question)
        forecast_block = maybe_forecast(question)
        if forecast_block:
            analysis += "\n\n### Forecast Output (Tool)\n" + forecast_block
        return recommend_chain.invoke(analysis)

    # ---- Wrap with history ----
    chain_with_history = RunnableWithMessageHistory(
        RunnableLambda(lambda inp: full_chain(inp["question"])),
        get_session_history,
        input_messages_key="question",
        history_messages_key="history",
    )

    def invoke(question: str, session_id: str = "default"):
        return chain_with_history.invoke(
            {"question": question},
            config={"configurable": {"session_id": session_id}},
        )

    return invoke
