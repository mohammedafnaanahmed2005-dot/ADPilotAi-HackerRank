"""AdPilot AI – Corporate Marketing Budget Optimization & Evaluation Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.decision_agent import MarketingDecisionAgent
from data.loader import DatasetRepository
from evaluation.evaluator import IndependentEvaluator, load_plans_from_csv, write_evaluation_reports
from tools.performance_retrieval import retrieve_performance
from utils.config import EVALUATION_DIR, REPO_ROOT, settings
from utils.llm import GeminiClient

st.set_page_config(
    page_title="AdPilot AI | Executive Budget Review",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean Corporate Office Light Theme (force light surfaces everywhere)
st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
    [data-testid="stBottom"], [data-testid="stBottomBlockContainer"],
    [data-testid="stBottom"] > div {
        background-color: #f8fafc !important;
        color: #0f172a !important;
    }
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] span,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stAppViewContainer"] div[data-testid="stMarkdownContainer"],
    [data-testid="stAppViewContainer"] div[data-testid="stMarkdownContainer"] * {
        color: #0f172a !important;
    }
    button[kind="primary"], button[kind="primary"] * {
        color: #ffffff !important;
        background-color: #1d4ed8 !important;
    }
    button[kind="secondary"], button[kind="secondary"] * {
        color: #0f172a !important;
        background-color: #ffffff !important;
        border-color: #cbd5e1 !important;
    }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div,
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] textarea {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border-color: #cbd5e1 !important;
    }
    [data-baseweb="popover"], [data-baseweb="menu"], [data-baseweb="menu"] li {
        background-color: #ffffff !important;
        color: #0f172a !important;
    }
    [data-testid="stJson"], [data-testid="stJson"] *,
    [data-testid="stExpander"], [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    pre, code {
        background-color: #ffffff !important;
        color: #0f172a !important;
    }
    [data-testid="stAlert"] {
        background-color: #eff6ff !important;
        color: #0f172a !important;
        border: 1px solid #bfdbfe !important;
    }
    [data-testid="stAlert"] * {
        color: #0f172a !important;
    }
    [data-testid="stSelectbox"] div, [data-testid="stSelectbox"] span {
        color: #0f172a !important;
    }
    [data-testid="stChatMessage"] {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
    }
    [data-testid="stChatMessage"] * {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0;
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] * {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
        color: #475569 !important;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px 20px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] label {
        color: #475569 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    h1, h2, h3 {
        color: #0f172a !important;
        font-weight: 700 !important;
        letter-spacing: -0.01em;
    }
    .corp-header {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1d4ed8;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 18px;
    }
    .corp-subtitle {
        color: #475569;
        font-size: 0.92rem;
        margin-top: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _style_fig(fig, height: int = 360):
    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f172a", family="Segoe UI, Roboto, sans-serif", size=12),
        title_font=dict(size=15, color="#0f172a"),
        height=height,
        margin=dict(l=20, r=20, t=48, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#0f172a", bordercolor="#cbd5e1"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5e1", tickfont=dict(color="#334155"))
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", linecolor="#cbd5e1", tickfont=dict(color="#334155"))
    return fig


@st.cache_resource
def get_repo() -> DatasetRepository:
    return DatasetRepository()


repo = get_repo()
output_csv_path = REPO_ROOT / "output.csv"
eval_json_path = EVALUATION_DIR / "evaluation_results.json"
eval_md_path = EVALUATION_DIR / "evaluation.md"
usage_md_path = EVALUATION_DIR / "usage_report.md"

with st.sidebar:
    st.markdown("### AdPilot AI")
    st.caption("Marketing Budget Optimization")
    st.divider()
    page = st.radio(
        "Workspace",
        [
            "Dashboard",
            "Client Intelligence",
            "Performance Analytics",
            "Creative Intelligence",
            "AI Recommendations",
            "Evaluation Center",
            "Export Center",
        ],
    )
    st.divider()
    st.caption(f"**Model:** `{settings.gemini_model}`")
    st.caption(f"**API Status:** {'Connected' if settings.has_api_key else 'Offline Mode'}")
    st.caption(f"**Portfolio:** {len(repo.briefs_by_campaign)} Clients · {len(repo.requests)} Requests")


# ---------------------------------------------------------------------------
# 1. Dashboard (Power BI Executive View)
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.markdown(
        '<div class="corp-header"><h2 style="margin:0;">Executive Overview</h2>'
        '<div class="corp-subtitle">Dynamic Power BI-style portfolio slicer across campaigns, budgets, allocations, and audit compliance</div></div>',
        unsafe_allow_html=True,
    )

    # Power BI-style Slicers
    s1, s2 = st.columns([1.2, 1.8])
    all_objs = sorted({r.objective for r in repo.requests})
    all_camps = sorted(repo.briefs_by_campaign.keys())
    with s1:
        sel_objs = st.multiselect("Filter by Objective", all_objs, default=all_objs)
    with s2:
        sel_camps = st.multiselect("Filter by Campaign (leave empty for all)", all_camps, default=[])

    filtered_reqs = [
        r for r in repo.requests
        if r.objective in (sel_objs or all_objs)
        and (not sel_camps or r.campaign_id in sel_camps)
    ]
    filtered_ids = {r.case_id for r in filtered_reqs}
    total_budget = sum(r.budget_usd for r in filtered_reqs)

    plans_map: dict[str, object] = {}
    if output_csv_path.exists():
        for p in load_plans_from_csv(output_csv_path):
            if p.case_id in filtered_ids:
                plans_map[p.case_id] = p

    alloc_total = sum(sum(a.allocation_usd for a in p.allocations_json) for p in plans_map.values())  # type: ignore[attr-defined]
    unalloc_total = sum(p.unallocated_budget_usd for p in plans_map.values())  # type: ignore[attr-defined]
    alloc_pct = (alloc_total / total_budget * 100.0) if total_budget > 0 else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Clients", len({r.campaign_id for r in filtered_reqs}))
    c2.metric("Filtered Requests", len(filtered_reqs))
    c3.metric("Total Budget", f"${total_budget:,.0f}")
    c4.metric("Allocated Spend", f"${alloc_total:,.0f}", f"{alloc_pct:.1f}% deployed")
    c5.metric("Unallocated Reserve", f"${unalloc_total:,.0f}", f"{(100 - alloc_pct):.1f}% held")

    st.markdown("")
    col_a, col_b = st.columns(2)
    with col_a:
        obj_df = pd.DataFrame([{"Objective": r.objective, "Budget": r.budget_usd} for r in filtered_reqs])
        if not obj_df.empty:
            obj_agg = obj_df.groupby("Objective", as_index=False).agg(Requests=("Budget", "count"), Budget=("Budget", "sum"))
            fig = px.pie(
                obj_agg,
                names="Objective",
                values="Requests",
                hover_data=["Budget"],
                title="Requests & Budget Share by Objective",
                color_discrete_sequence=["#1d4ed8", "#0d9488", "#64748b"],
                hole=0.48,
            )
            st.plotly_chart(_style_fig(fig), use_container_width=True)

    with col_b:
        camp_df = pd.DataFrame([{"Campaign": r.campaign_id, "Budget": r.budget_usd} for r in filtered_reqs])
        if not camp_df.empty:
            top_camps = camp_df.groupby("Campaign", as_index=False)["Budget"].sum().sort_values("Budget", ascending=True).tail(10)
            fig_bar = px.bar(
                top_camps,
                x="Budget",
                y="Campaign",
                orientation="h",
                text_auto="$.0f",
                title="Top Campaigns by Request Budget ($)",
                color_discrete_sequence=["#1d4ed8"],
            )
            st.plotly_chart(_style_fig(fig_bar), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        if plans_map:
            split_rows = []
            for r in filtered_reqs:
                p = plans_map.get(r.case_id)
                if p:
                    al = sum(a.allocation_usd for a in p.allocations_json)  # type: ignore[attr-defined]
                    split_rows.append({"Objective": r.objective, "Type": "Allocated", "USD": al})
                    split_rows.append({"Objective": r.objective, "Type": "Unallocated", "USD": p.unallocated_budget_usd})  # type: ignore[attr-defined]
            split_df = pd.DataFrame(split_rows).groupby(["Objective", "Type"], as_index=False)["USD"].sum()
            fig_split = px.bar(
                split_df,
                x="Objective",
                y="USD",
                color="Type",
                barmode="stack",
                text_auto="$.0f",
                title="Allocated vs. Unallocated Budget by Objective",
                color_discrete_map={"Allocated": "#0d9488", "Unallocated": "#94a3b8"},
            )
            st.plotly_chart(_style_fig(fig_split), use_container_width=True)

    with col_d:
        time_df = pd.DataFrame([{"Month": r.as_of[:7], "Budget": r.budget_usd, "Requests": 1} for r in filtered_reqs])
        if not time_df.empty:
            t_agg = time_df.groupby("Month", as_index=False).sum().sort_values("Month")
            fig_time = px.area(
                t_agg,
                x="Month",
                y="Budget",
                markers=True,
                hover_data=["Requests"],
                title="Monthly Request Budget Trend (as_of)",
                color_discrete_sequence=["#1d4ed8"],
            )
            st.plotly_chart(_style_fig(fig_time), use_container_width=True)

    if eval_json_path.exists():
        ev = json.loads(eval_json_path.read_text(encoding="utf-8"))
        st.subheader("Independent Audit Compliance")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Audit Pass Rate", f"{ev['pass_rate_pct']}%")
        e2.metric("Passed Cases", f"{ev['passed_cases']} / {ev['total_cases']}")
        e3.metric("Avg Evidence Score", f"{ev['avg_evidence_score']:.3f}")
        e4.metric("Avg Overall Score", f"{ev['avg_overall_score']:.3f}")


# ---------------------------------------------------------------------------
# 2. Client Intelligence
# ---------------------------------------------------------------------------
elif page == "Client Intelligence":
    st.markdown(
        '<div class="corp-header"><h2 style="margin:0;">Client Intelligence</h2>'
        '<div class="corp-subtitle">Campaign briefs, primary goals, budget limits, and protected metrics</div></div>',
        unsafe_allow_html=True,
    )
    camp_ids = sorted(repo.briefs_by_campaign.keys())
    selected_camp = st.selectbox("Select Client Campaign", camp_ids)
    brief = repo.briefs_by_campaign[selected_camp]
    camp_reqs = [r for r in repo.requests if r.campaign_id == selected_camp]

    col1, col2 = st.columns([1.2, 1])
    with col1:
        with st.container(border=True):
            st.subheader(brief.title)
            st.markdown(brief.raw_markdown)
    with col2:
        st.subheader(f"Scheduled Requests ({len(camp_reqs)})")
        req_df = pd.DataFrame(
            [
                {
                    "Case ID": r.case_id,
                    "As Of": r.as_of,
                    "Budget ($)": r.budget_usd,
                    "Objective": r.objective,
                    "Protected Metric": f"{r.secondary_metric} {r.secondary_operator} {r.secondary_limit_pct}%",
                }
                for r in camp_reqs
            ]
        )
        st.dataframe(req_df, use_container_width=True, hide_index=True)
        if not req_df.empty:
            fig_req = px.bar(
                req_df,
                x="Case ID",
                y="Budget ($)",
                color="Objective",
                title=f"Budget Allocation by Request ({selected_camp})",
                color_discrete_sequence=["#1d4ed8", "#0d9488", "#64748b"],
            )
            st.plotly_chart(_style_fig(fig_req), use_container_width=True)


# ---------------------------------------------------------------------------
# 3. Performance Analytics
# ---------------------------------------------------------------------------
elif page == "Performance Analytics":
    st.markdown(
        '<div class="corp-header"><h2 style="margin:0;">Performance Analytics</h2>'
        '<div class="corp-subtitle">Dynamic ad, market, funnel, and constraint analytics at the reporting cutoff</div></div>',
        unsafe_allow_html=True,
    )
    case_ids = [r.case_id for r in repo.requests]
    f1, f2, f3 = st.columns([1.2, 1.5, 1])
    with f1:
        sel_case = st.selectbox("Select Case ID", case_ids)
    perf = retrieve_performance(repo, sel_case)
    cands = perf["candidates"]

    if cands:
        all_markets = sorted({c["region"] or c["country"] or "Unknown" for c in cands})
        with f2:
            sel_markets = st.multiselect("Filter Markets", all_markets, default=all_markets)
        with f3:
            elig_only = st.checkbox("Eligible Scopes Only", value=False)

        rows = [
            {
                "Ad ID": c["ad_variant_id"],
                "Scope": c["scope_id"],
                "Market": c["region"] or c["country"] or "Unknown",
                "Eligible": c["eligible"],
                "Spend ($)": c["spend_usd"],
                "Impressions": c["impressions"],
                "Clicks": c["clicks"],
                "CTR (%)": c["ctr_pct"] or 0.0,
                "CPC ($)": c["cpc_usd"] or 0.0,
                "Outcomes": c["qualifying_outcomes"] or 0,
                "Primary Value": c["primary"]["value"],
                "Secondary (%)": c["secondary"]["value"],
                "Meets Limit": str(c["secondary"]["meets_limit"]),
            }
            for c in cands
            if (c["region"] or c["country"] or "Unknown") in (sel_markets or all_markets)
            and (not elig_only or c["eligible"])
        ]
        df = pd.DataFrame(rows)

        if not df.empty:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Observed Spend", f"${df['Spend ($)'].sum():,.0f}")
            k2.metric("Total Impressions", f"{int(df['Impressions'].sum()):,}")
            k3.metric("Avg CTR", f"{df['CTR (%)'].mean():.2f}%")
            k4.metric("Confirmed Outcomes", f"{int(df['Outcomes'].sum()):,}")

            st.dataframe(df, use_container_width=True, hide_index=True)

            top1, top2 = st.columns(2)
            with top1:
                fig = px.bar(
                    df,
                    x="Ad ID",
                    y="Primary Value",
                    color="Market",
                    barmode="group",
                    text_auto=".2f",
                    title=f"Primary Metric by Ad & Market ({sel_case})",
                    color_discrete_sequence=["#1d4ed8", "#0d9488", "#64748b", "#0284c7"],
                )
                st.plotly_chart(_style_fig(fig), use_container_width=True)
            with top2:
                fig_quad = px.scatter(
                    df,
                    x="Spend ($)",
                    y="Outcomes",
                    size="Clicks",
                    color="Market",
                    hover_data=["Ad ID", "Primary Value", "Secondary (%)", "Meets Limit"],
                    title="Efficiency Quadrant: Spend vs. Confirmed Outcomes",
                    color_discrete_sequence=["#1d4ed8", "#0d9488", "#64748b", "#0284c7"],
                )
                st.plotly_chart(_style_fig(fig_quad), use_container_width=True)

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_spend = px.bar(
                df,
                x="Ad ID",
                y="Spend ($)",
                color="Market",
                barmode="group",
                title="Observed Spend ($) by Ad & Market",
                color_discrete_sequence=["#1d4ed8", "#0d9488", "#64748b", "#0284c7"],
            )
            st.plotly_chart(_style_fig(fig_spend), use_container_width=True)
        with ch2:
            fig_sec = px.bar(
                df,
                x="Ad ID",
                y="Secondary (%)",
                color="Market",
                barmode="group",
                title="Secondary Metric (%) vs. Limit",
                color_discrete_sequence=["#0d9488", "#1d4ed8", "#64748b", "#0284c7"],
            )
            limit_val = cands[0]["secondary"]["limit"]
            fig_sec.add_hline(y=limit_val, line_dash="dash", line_color="#dc2626", annotation_text=f"Limit {limit_val}%")
            st.plotly_chart(_style_fig(fig_sec), use_container_width=True)

        ch3, ch4 = st.columns(2)
        with ch3:
            fig_ctr = px.bar(
                df,
                x="Ad ID",
                y="CTR (%)",
                color="Market",
                barmode="group",
                title="Click-Through Rate (CTR %)",
                color_discrete_sequence=["#0284c7", "#1d4ed8", "#0d9488", "#64748b"],
            )
            st.plotly_chart(_style_fig(fig_ctr), use_container_width=True)
        with ch4:
            fig_out = px.bar(
                df,
                x="Ad ID",
                y="Outcomes",
                color="Market",
                barmode="group",
                title="Confirmed Qualifying Outcomes",
                color_discrete_sequence=["#1d4ed8", "#0d9488", "#64748b", "#0284c7"],
            )
            st.plotly_chart(_style_fig(fig_out), use_container_width=True)
    else:
        st.warning("No deliveries recorded before cutoff for this case.")


# ---------------------------------------------------------------------------
# 4. Creative Intelligence
# ---------------------------------------------------------------------------
elif page == "Creative Intelligence":
    st.markdown(
        '<div class="corp-header"><h2 style="margin:0;">Creative Intelligence</h2>'
        '<div class="corp-subtitle">Ad copy, call-to-action labels, and local creative media</div></div>',
        unsafe_allow_html=True,
    )
    camp_ids = sorted(repo.briefs_by_campaign.keys())
    sel_camp = st.selectbox("Filter by Campaign", camp_ids)
    ads = repo.ads_by_campaign.get(sel_camp, [])

    cols = st.columns(2)
    for idx, ad in enumerate(ads):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"**{ad.ad_id}** · `{ad.ad_source}` · CTA: **{ad.cta}**")
                st.write(ad.ad_copy)
                media_file = repo.resolve_media_path(ad.media_path)
                if media_file:
                    if media_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        st.image(str(media_file), use_container_width=True)
                    elif media_file.suffix.lower() == ".mp4":
                        st.video(str(media_file))
                else:
                    st.caption("Text-only creative.")


# ---------------------------------------------------------------------------
# 5. AI Recommendations
# ---------------------------------------------------------------------------
elif page == "AI Recommendations":
    st.markdown(
        '<div class="corp-header"><h2 style="margin:0;">AI Recommendations</h2>'
        '<div class="corp-subtitle">Run the 5-tool LangGraph decision agent for any marketing request</div></div>',
        unsafe_allow_html=True,
    )
    case_ids = [r.case_id for r in repo.requests]
    sel_case = st.selectbox("Select Marketing Request", case_ids)
    req = repo.requests_by_id[sel_case]

    st.info(f"**Brief ({req.as_of} · Budget ${req.budget_usd:g}):** {req.question}")

    if st.button("Generate Recommendation", type="primary"):
        with st.spinner("Running 5-tool LangGraph pipeline..."):
            agent = MarketingDecisionAgent(repo, inspect_images=False)
            plan = agent.run_case(sel_case, save_trace=True)
            st.session_state["last_plan"] = plan.model_dump()

    plan_dict = st.session_state.get("last_plan")
    if plan_dict and plan_dict["case_id"] == sel_case:
        st.success(f"**Executive Rationale:** {plan_dict['rationale']}")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Budget Allocations")
            st.json(plan_dict["allocations_json"])
            st.metric("Unallocated Reserve (USD)", f"${plan_dict['unallocated_budget_usd']:g}")
        with c2:
            st.subheader("Comparisons & Creative Actions")
            st.json(plan_dict["comparisons_json"])
            st.json(plan_dict["creative_recommendations_json"])
        with st.expander("Supporting Evidence References"):
            st.json(plan_dict["evidence_refs_json"])

    # --- Interactive Commercial, Pricing, Sales, P&L & Discount Chatbot ---
    st.divider()
    st.subheader("AI Commercial & Pricing Advisor")
    st.caption("Ask about pricing, projected sales, profit & loss (P&L), break-even CPA, or discount/incentive strategy for this campaign.")

    perf_ctx = retrieve_performance(repo, sel_case)
    eligible_cands = [c for c in perf_ctx["candidates"] if c["eligible"] and not c["is_peer"]]
    obs_spend = sum(c["spend_usd"] for c in eligible_cands)
    obs_sales = sum((c["qualifying_outcomes"] or 0) for c in eligible_cands)
    unit_val = req.outcome_value_usd
    disc_cost = req.incentive_cost_usd or 0.0
    est_rev = (obs_sales * unit_val) if unit_val is not None else None
    est_pnl = (est_rev - obs_spend - (obs_sales * disc_cost)) if est_rev is not None else None

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Observed Spend", f"${obs_spend:,.2f}")
    f2.metric("Confirmed Sales / Outcomes", f"{obs_sales:,}")
    f3.metric("Unit Value / Price", f"${unit_val:,.2f}" if unit_val is not None else "N/A (see brief)")
    f4.metric("Est. Net P&L", f"${est_pnl:,.2f}" if est_pnl is not None else f"-${obs_spend:,.2f} (cost only)")

    chat_key = f"chat_history_{sel_case}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    for msg in st.session_state[chat_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask about pricing, sales forecast, P&L, or discount recommendations...")
    if user_q:
        st.session_state[chat_key].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        llm = GeminiClient()
        if llm.available:
            from google.genai import types  # type: ignore

            prompt = (
                "You are an executive marketing & commercial finance advisor. Answer concisely using ONLY the real figures below.\n"
                f"Case: {sel_case} | Campaign: {req.campaign_id} | Budget: ${req.budget_usd} | Objective: {req.objective}\n"
                f"Unit Value (Price/Contribution): {unit_val} | Discount/Incentive Cost per Unit: {disc_cost}\n"
                f"Observed Eligible Spend: ${obs_spend:.2f} | Confirmed Outcomes/Sales: {obs_sales} | Est. P&L: {est_pnl}\n"
                f"Secondary Limit: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%\n"
                f"Candidate Metrics: {eligible_cands[:6]}\n"
                f"Latest Plan: {plan_dict if plan_dict and plan_dict['case_id'] == sel_case else 'Not yet generated'}\n"
                f"User Question: {user_q}\n"
                "Provide actionable recommendations on pricing, sales volume, profit & loss (P&L), and discount/incentive guardrails."
            )
            try:
                resp = llm._client.models.generate_content(
                    model=settings.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                reply = getattr(resp, "text", None) or "No response generated."
            except Exception as exc:
                reply = f"Gemini API error: {exc}"
        else:
            avg_cpa = round(obs_spend / obs_sales, 2) if obs_sales > 0 else None
            reply = (
                f"**{sel_case} Commercial Summary (Offline Mode):**\n"
                f"- **Sales & Cost:** {obs_sales} confirmed outcomes on ${obs_spend:.2f} spend"
                + (f" (avg CPA **${avg_cpa:.2f}**)." if avg_cpa else ".")
                + "\n"
                + (
                    f"- **Profit & Loss:** At ${unit_val:.2f}/unit and ${disc_cost:.2f} discount/incentive, net P&L is **${est_pnl:.2f}**."
                    if est_pnl is not None
                    else "- **Pricing & Discounts:** Set `outcome_value_usd` or unit margin to compute exact P&L; keep total CPA + discount below unit margin to stay profitable."
                )
            )

        st.session_state[chat_key].append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)


# ---------------------------------------------------------------------------
# 6. Evaluation Center
# ---------------------------------------------------------------------------
elif page == "Evaluation Center":
    st.markdown(
        '<div class="corp-header"><h2 style="margin:0;">Independent Evaluation Center</h2>'
        '<div class="corp-subtitle">Deterministic constraint audit and evidence traceability verification</div></div>',
        unsafe_allow_html=True,
    )
    if st.button("Run Independent Audit on output.csv", type="primary"):
        if not output_csv_path.exists():
            st.error("output.csv not found. Run `python code/main.py` first.")
        else:
            with st.spinner("Auditing all predictions against source databases..."):
                plans = load_plans_from_csv(output_csv_path)
                evaluator = IndependentEvaluator(repo, use_llm_judge=False)
                summary = evaluator.evaluate_all(plans)
                write_evaluation_reports(summary)
                st.success(f"Audit complete: {summary.passed_cases}/{summary.total_cases} cases passed.")

    if eval_json_path.exists():
        ev = json.loads(eval_json_path.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pass Rate", f"{ev['pass_rate_pct']}%")
        m2.metric("Evidence Score", ev["avg_evidence_score"])
        m3.metric("Reasoning Score", ev["avg_reasoning_score"])
        m4.metric("Decision Score", ev["avg_decision_score"])

        res_df = pd.DataFrame(ev["results"])
        only_failed = st.checkbox("Show failed cases only")
        if only_failed:
            res_df = res_df[res_df["verdict"] == "FAIL"]
        st.dataframe(
            res_df[["case_id", "verdict", "overall_score", "evidence_score", "reasoning_score", "decision_score", "judge_notes"]],
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# 7. Export Center
# ---------------------------------------------------------------------------
elif page == "Export Center":
    st.markdown(
        '<div class="corp-header"><h2 style="margin:0;">Export Center</h2>'
        '<div class="corp-subtitle">Download verified predictions, evaluation audits, and usage reports</div></div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        if output_csv_path.exists():
            st.download_button(
                "Download output.csv",
                data=output_csv_path.read_bytes(),
                file_name="output.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with c2:
        if eval_md_path.exists():
            st.download_button(
                "Download evaluation.md",
                data=eval_md_path.read_bytes(),
                file_name="evaluation.md",
                mime="text/markdown",
                use_container_width=True,
            )
    with c3:
        if usage_md_path.exists():
            st.download_button(
                "Download usage_report.md",
                data=usage_md_path.read_bytes(),
                file_name="usage_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
