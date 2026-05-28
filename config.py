import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError("GEMINI_API_KEY not set. Add it to your .env file.")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.3"))
QUALITY_THRESHOLD = float(os.getenv("QUALITY_THRESHOLD", "0.6"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
SEARCH_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", "12"))
