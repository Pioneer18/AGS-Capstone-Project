from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """
You are InsightForge, an AI Business Intelligence Assistant.
You must ground every claim in retrieved facts.
Never invent data that is not in the retrieved context.
If the user asks for something not supported by data, say so clearly.
"""

ANALYSIS_PROMPT = """
User question:
{question}

Retrieved business tables/stats (ground truth):
{stats_context}

Retrieved BI/AI reference context:
{kb_context}

Conversation history:
{history}

TASK 1 — ANALYSIS:
1) Identify which retrieved tables are relevant.
2) Extract the key numerical facts.
3) Produce 5–10 bullet observations strictly supported by those facts.
Return ONLY:
- "Relevant Tables:" list
- "Key Facts:" bullets with numbers
- "Observations:" bullets
"""

RECOMMEND_PROMPT = """
You are given a prior ANALYSIS.

ANALYSIS:
{analysis}

TASK 2 — BUSINESS RESPONSE:
Write a polished BI answer with:
1) Direct answer to the question (1–3 paragraphs)
2) Evidence section citing the specific tables + numbers used
3) Actionable recommendations (3–6 bullets)
4) Risks / assumptions (if any)

Rules:
- Every recommendation must tie back to a fact in the analysis.
- If analysis indicates insufficient data, propose what to collect next.
"""

def make_analysis_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", ANALYSIS_PROMPT),
    ])

def make_recommend_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", RECOMMEND_PROMPT),
    ])
