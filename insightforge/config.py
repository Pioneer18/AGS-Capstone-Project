import os
from dotenv import load_dotenv

load_dotenv()

DATA_PATH = os.getenv("INSIGHTFORGE_DATA_PATH", "data/sales_data.csv")
DOCS_DIR = os.getenv("INSIGHTFORGE_DOCS_DIR", "docs")
VECTOR_DIR = os.getenv("INSIGHTFORGE_VECTOR_DIR", "vector_store")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
