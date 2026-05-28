# Multi-Agent Research Assistant

A production-ready AI research tool that dispatches a team of specialized agents to search the web, score relevance, summarize findings, fact-check quality, and compile citations — all orchestrated by a Gemini-powered supervisor. Ask any question and get a structured, fully cited research report in seconds.

**100% free to run** — uses Google Gemini free tier, DuckDuckGo (no API key), and HuggingFace models (local, no API key).

---

## How It Works

Instead of one AI doing everything, this system splits the job across 6 specialist agents:

```
Your Question
     │
     ▼
┌─────────────┐
│  SUPERVISOR │  Gemini LLM — reads your query, refines it, decides what to do
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  WEB SEARCH │  Fetches 20 live results from DuckDuckGo right now
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  RELEVANCE  │  BGE Reranker ML model — scores & filters results (0.0–1.0)
│   SCORER    │  Throws out irrelevant results before they reach the LLM
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ SUMMARIZER  │  Gemini writes a full 6-section research report with citations
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   QUALITY   │  DeBERTa NLI model — fact-checks every sentence against sources
│   SCORER    │  Flags contradictions → triggers retry if quality too low
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  CITATION   │  Deduplicates sources, formats APA citations, builds final report
│   BUILDER   │
└─────────────┘
```

If quality is too low, the Supervisor is notified, refines the search query, and the pipeline reruns automatically (up to 2 retries).

---

## Output

Every query produces a structured research report:

```
## Overview
Quantum computing harnesses quantum mechanics to solve problems beyond
classical computers [1][2]...

## Key Findings
- Qubits can exist in superposition — 0, 1, or both simultaneously [3]
- Entanglement links qubits to perform exponentially faster calculations [4]
- IBM, Google, and others are racing to build fault-tolerant systems [5][6]

## In-Depth Analysis
Four paragraphs of detailed technical analysis with citations...

## Practical Implications
Real-world impact on cryptography, drug discovery, optimization...

## Current Challenges & Limitations
Decoherence, error rates, scalability barriers...

## Conclusion
Synthesis and future directions...

SOURCES:
[1] What Is Quantum Computing? — IBM. (n.d.). Retrieved from https://ibm.com/...
[2] Quantum Computing Explained — MIT Technology Review. (n.d.). Retrieved from ...
...

Quality Score: 0.45/1.00 | Sources Used: 18 | Search Results Evaluated: 20
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) | Agent workflow graph with retry loops |
| LLM | Google Gemini 2.5 Flash | Supervisor routing + report writing |
| Web Search | DuckDuckGo (`ddgs`) | Live web results, no API key needed |
| Relevance Scoring | `BAAI/bge-reranker-large` | State-of-the-art query-document reranker |
| Quality Evaluation | `cross-encoder/nli-deberta-v3-small` | NLI-based fact-checking |
| Deduplication | `all-MiniLM-L6-v2` | Semantic dedup of near-identical sources |
| LLM Framework | LangChain | Prompt templates for summarization |

---

## Setup

### 1. Clone & create virtual environment

```bash
git clone https://github.com/your-username/multi-agent-research-assistant.git
cd multi-agent-research-assistant

python -m venv .venv
source .venv/bin/activate        # Linux / Mac
.venv\Scripts\activate           # Windows
```

### 2. Install dependencies

```bash
# Install CPU-only torch first (smaller, no CUDA needed)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install everything else
pip install -r requirements.txt
```

### 3. Add your Gemini API key

Get a free key at [https://aistudio.google.com](https://aistudio.google.com) → "Get API key"

```bash
cp .env.example .env
# Open .env and paste your key
```

`.env` contents:
```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
SEARCH_MAX_RESULTS=20
```

### 4. Download ML models (one-time, ~1.7 GB)

```bash
python warmup.py
```

Models are cached in `~/.cache/huggingface/` and reused on every subsequent run.

---

## Usage

```bash
# Pass query as argument
python main.py "what are the latest breakthroughs in fusion energy"

# Or let it prompt you
python main.py
```

You'll see live progress as each agent completes:

```
Model: gemini-2.5-flash
Query: 'what are the latest breakthroughs in fusion energy'

============================================================
  ✓ supervisor
  ✓ web_search
  ✓ relevance_scorer
  ✓ summarizer
  ✓ quality_scorer
  ✓ citation_builder

============================================================
[full research report printed here]
```

---

## Configuration

All settings are controlled via `.env` — no code changes needed:

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | required | Your Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Any Gemini model name |
| `SEARCH_MAX_RESULTS` | `20` | Number of web results to fetch |
| `RELEVANCE_THRESHOLD` | `0.3` | Min score to keep a result (0.0–1.0) |
| `QUALITY_THRESHOLD` | `0.6` | Min NLI entailment ratio to skip retry |
| `MAX_RETRIES` | `2` | Max pipeline retries on low quality |

---

## Project Structure

```
multi-agent-research-assistant/
│
├── main.py                   # Entry point
├── config.py                 # Loads .env, exports all settings
├── warmup.py                 # Pre-downloads ML models
├── requirements.txt
│
├── graph/
│   ├── workflow.py           # LangGraph graph — nodes, edges, compile
│   ├── state.py              # ResearchState TypedDict (10 fields)
│   └── router.py             # Conditional routing functions
│
├── agents/
│   ├── supervisor.py         # Gemini function-calling supervisor
│   ├── web_search.py         # DuckDuckGo search + normalization
│   ├── relevance_scorer.py   # BGE Reranker filtering
│   ├── summarizer.py         # Gemini report generation
│   ├── quality_scorer.py     # NLI-based fact checking
│   └── citation_builder.py   # Dedup + APA formatting + final report
│
├── models/
│   ├── reranker.py           # BGE Reranker singleton loader
│   ├── nli_scorer.py         # DeBERTa NLI singleton loader
│   └── embedder.py           # MiniLM embedder singleton loader
│
└── utils/
    ├── prompts.py            # Summarization prompt + helper functions
    ├── formatters.py         # APA citation formatter
    └── logger.py             # Console logger
```

---

## Rate Limits

Gemini 2.5 Flash free tier: **5 requests per minute**. Each query uses 2–4 Gemini calls (supervisor + summarizer, possibly more on retries). Normal single-user usage stays well within this limit. The supervisor already includes automatic retry with backoff on `429` errors.

---

## Cost

**$0** — everything runs on free tiers:
- Google Gemini API: free (5 req/min, 1M tokens/day)
- DuckDuckGo: free, no account needed
- ML models: free, run locally on CPU
