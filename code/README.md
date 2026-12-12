# AdPilot AI – Agentic Marketing Budget Optimization System

AdPilot AI is a multi-step LangGraph marketing decision agent and independent evaluation system built for the **HackerRank Orchestrate – December 2026** challenge.

## Architecture

1. **Marketing Decision Agent (`agent/decision_agent.py`)**:
   - **Tool A (`tools/brief_retrieval.py`)**: Retrieves client briefs, objectives, budget limits, eligible/ineligible scopes, and active `ad_limits` as of `as_of`.
   - **Tool B (`tools/performance_retrieval.py`)**: Aggregates deliveries, qualifying outcomes, secondary metrics, and completed A/B tests strictly respecting `as_of` and `settles_on` cutoffs.
   - **Tool C (`tools/creative_inspection.py`)**: Inspects ad copy, CTAs, video segment engagement, and local image creatives (via Gemini Vision when `GEMINI_API_KEY` is configured).
   - **Tool D (`tools/decision_comparison.py`)**: Filters ineligible/peer/cap-zero/failing options and ranks candidates by `cost_per_outcome`, `net_value`, or `max_confirmed_outcomes`.
   - **Tool E (`optimization/budget_optimizer.py`)**: Deterministically allocates budgets within request, scope, and ad caps while preserving unsupported budget as `unallocated_budget_usd`.
2. **Independent Evaluation Agent (`evaluation/evaluator.py`)**:
   - Audits every generated plan in `output.csv` directly against the raw SQLite and CSV sources, verifying budget reconciliation, scope eligibility, spend caps, secondary metric compliance, evidence `source_id` traceability, and metric accuracy.

## Setup & Reproduction

```bash
pip install -r code/requirements.txt
cp code/.env.example code/.env  # Optional: add GEMINI_API_KEY for live Gemini reasoning & vision
python code/main.py
```

This generates:
- `output.csv` at the repository root (500 scored requests)
- `code/evaluation/evaluation.md` and `code/evaluation/evaluation_results.json`
- `code/evaluation/usage_report.md`
- `code/traces/<case_id>.json`

Run the independent evaluator standalone:

```bash
python code/evaluation/main.py
```

Run automated tests:

```bash
pytest code/tests/test_adpilot.py -v
```

## Streamlit Dashboard & Cloud Deployment

Run locally:

```bash
streamlit run code/app.py
```

### Deploying to Streamlit Community Cloud
1. Push the `code/` implementation (excluding `.env` and private datasets) to a GitHub repository.
2. In Streamlit Community Cloud, set **Main file path** to `code/app.py` (or `app.py` if deploying from `code/`).
3. Add `GEMINI_API_KEY` and `GEMINI_MODEL` in **App Settings -> Secrets**.

## Reproducibility & Nondeterminism
All metric calculations, cutoff filtering, secondary limit checks, and budget allocations are 100% deterministic in Python. When `GEMINI_API_KEY` is provided, qualitative rationale synthesis, creative recommendations, and vision descriptions use `gemini-2.5-flash` at `temperature=0.1` and may exhibit minor phrasing variation across runs.
