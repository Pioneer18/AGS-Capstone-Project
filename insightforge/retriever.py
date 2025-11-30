from typing import List
from langchain_core.documents import Document

class PandasStatsRetriever:
    """
    Retrieves computed stats snippets from pandas results.
    Adds light relevance ranking and insufficiency guard.
    """

    def __init__(self, stats):
        self.stats = stats

    def _to_doc(self, title: str, df_or_text) -> Document:
        if hasattr(df_or_text, "to_markdown"):
            content = df_or_text.to_markdown(index=False)
        else:
            content = str(df_or_text)
        return Document(
            page_content=f"### {title}\n{content}",
            metadata={"source": "pandas_stats", "title": title},
        )

    def get_relevant_documents(self, query: str) -> List[Document]:
        q = query.lower()

        buckets = []
        # Always include overall summary first
        buckets.append(("overall", self._to_doc("Overall Summary", self.stats.overall)))

        if any(k in q for k in ["year", "time", "trend", "over time", "monthly", "annual", "yoy"]):
            buckets.append(("time", self._to_doc("Sales by Year", self.stats.by_year)))

        if any(k in q for k in ["product", "widget", "sku", "item", "category"]):
            buckets.append(("product", self._to_doc("Sales by Product", self.stats.by_product)))
            buckets.append(("product", self._to_doc("Satisfaction by Product", self.stats.satisfaction_by_product)))

        if any(k in q for k in ["region", "north", "south", "east", "west", "geography", "location"]):
            buckets.append(("region", self._to_doc("Sales by Region", self.stats.by_region)))
            buckets.append(("region", self._to_doc("Satisfaction by Region", self.stats.satisfaction_by_region)))

        if any(k in q for k in ["gender", "male", "female", "demographic", "segment", "age"]):
            buckets.append(("demo", self._to_doc("Sales by Gender", self.stats.by_gender)))

        # forecasting hint
        if any(k in q for k in ["forecast", "predict", "next", "future", "projection"]):
            buckets.append(("time", self._to_doc("Sales by Year", self.stats.by_year)))

        # If nothing matched, return top 3 analytic cuts
        if len(buckets) == 1:
            buckets.extend([
                ("time", self._to_doc("Sales by Year", self.stats.by_year)),
                ("product", self._to_doc("Sales by Product", self.stats.by_product)),
                ("region", self._to_doc("Sales by Region", self.stats.by_region)),
            ])

        # simple relevance ordering: overall → domain buckets mentioned in query
        priority = []
        if "time" in [b[0] for b in buckets]: priority.append("time")
        if "product" in [b[0] for b in buckets]: priority.append("product")
        if "region" in [b[0] for b in buckets]: priority.append("region")
        if "demo" in [b[0] for b in buckets]: priority.append("demo")

        ordered = [doc for tag, doc in buckets if tag == "overall"]
        for p in priority:
            ordered.extend([doc for tag, doc in buckets if tag == p])

        return ordered
