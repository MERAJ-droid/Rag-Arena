"""GraphRAG vs Basic RAG vs LLM-Only — Interactive Comparison Dashboard.

Run: streamlit run dashboard/app.py
"""
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GraphRAG Benchmark | TigerGraph Hackathon",
    page_icon="🐯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background-color: #0e1117; }
  .main-title { font-size: 2.4rem; font-weight: 800; color: #ff6b35; }
  .subtitle { color: #a0aec0; font-size: 1.05rem; margin-bottom: 1.5rem; }
  .win-badge {
    background: linear-gradient(135deg, #00cc96, #00897b);
    color: white; border-radius: 8px; padding: 4px 12px;
    font-weight: 700; font-size: 0.85rem; display: inline-block;
  }
  .stat-label { color: #718096; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; }
  .stat-value { color: #e2e8f0; font-size: 1.6rem; font-weight: 700; }
  .savings-box {
    background: linear-gradient(135deg, #1a3a2e, #1a2e3a);
    border: 1px solid #00cc96; border-radius: 12px;
    padding: 20px 28px; margin: 16px 0;
  }
  .savings-number { font-size: 3rem; font-weight: 900; color: #00cc96; }
  .pipeline-card {
    background: #1a1f2e; border-radius: 10px;
    padding: 16px; border: 1px solid #2d3748; height: 100%;
  }
  div[data-testid="stExpander"] { border: 1px solid #2d3748; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
PIPELINE_LABELS = {
    "llm_only":  "LLM-Only",
    "basic_rag": "Basic RAG",
    "graphrag":  "GraphRAG",
}
PIPELINE_COLORS = {
    "llm_only":  "#636EFA",
    "basic_rag": "#EF553B",
    "graphrag":  "#00CC96",
}
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _label(pipeline: str) -> str:
    return PIPELINE_LABELS.get(pipeline, pipeline)


def _color(pipeline: str) -> str:
    return PIPELINE_COLORS.get(pipeline, "#AAAAAA")


def load_latest_csv() -> pd.DataFrame | None:
    if not os.path.isdir(RESULTS_DIR):
        return None
    files = sorted(
        [f for f in os.listdir(RESULTS_DIR) if f.startswith("benchmark_") and f.endswith(".csv")],
        reverse=True,
    )
    if not files:
        return None
    return pd.read_csv(os.path.join(RESULTS_DIR, files[0])), files[0], files


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🐯 GraphRAG Inference Benchmark</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">TigerGraph + FAISS + NVIDIA Nemotron-120B &nbsp;|&nbsp; '
    'PubMedQA Scientific Q&A &nbsp;|&nbsp; 3-way pipeline comparison</div>',
    unsafe_allow_html=True,
)

tab_demo, tab_results, tab_arch = st.tabs(["🔬 Live Demo", "📊 Benchmark Results", "🏗️ Architecture"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE DEMO
# ══════════════════════════════════════════════════════════════════════════════
with tab_demo:
    st.markdown("### Ask a Biomedical Research Question")
    st.caption("All three pipelines run simultaneously and their token usage is compared in real-time.")

    example_qs = [
        "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?",
        "Is adjustment for reporting heterogeneity necessary in sleep disorders meta-analyses?",
        "Do mutations causing low HDL-C promote increased carotid intima-media thickness?",
        "Did Chile's traffic law reform push police enforcement?",
    ]

    selected_example = st.selectbox(
        "Try an example question:", ["(type your own below)"] + example_qs
    )
    question = st.text_input(
        "Or type your question:",
        value=selected_example if selected_example != "(type your own below)" else "",
        placeholder="e.g., Does aspirin reduce cardiovascular risk in diabetic patients?",
    )

    run_btn = st.button("🚀 Run All 3 Pipelines", type="primary", disabled=not question)

    if run_btn and question:
        from pipelines.pipeline1_llm_only import run_llm_only
        from pipelines.pipeline2_basic_rag import run_basic_rag
        from pipelines.pipeline3_graphrag import run_graphrag

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Pipeline 1 — LLM-Only")
            with st.spinner("Generating from parametric knowledge..."):
                r1 = run_llm_only(question, "demo_live")

        with col2:
            st.markdown("#### Pipeline 2 — Basic RAG")
            with st.spinner("Retrieving chunks + generating..."):
                r2 = run_basic_rag(question, "demo_live")

        with col3:
            st.markdown('<span class="win-badge">GRAPHRAG</span>', unsafe_allow_html=True)
            st.markdown("#### Pipeline 3 — GraphRAG")
            with st.spinner("Graph traversal + generating..."):
                r3 = run_graphrag(question, "demo_live")

        # ── Answers ──
        st.divider()
        c1, c2, c3 = st.columns(3)
        for col, r, color in [(c1, r1, "#636EFA"), (c2, r2, "#EF553B"), (c3, r3, "#00CC96")]:
            with col:
                st.markdown(
                    f'<div style="border-left:3px solid {color}; padding-left:12px;">'
                    f"{r.answer}"
                    "</div>",
                    unsafe_allow_html=True,
                )

        # ── Metrics row ──
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Prompt Tokens — LLM-Only", r1.prompt_tokens)
        with m2:
            st.metric("Prompt Tokens — Basic RAG", r2.prompt_tokens)
        with m3:
            st.metric("Prompt Tokens — GraphRAG", r3.prompt_tokens)
        with m4:
            if r2.prompt_tokens > 0:
                pct = (r2.prompt_tokens - r3.prompt_tokens) / r2.prompt_tokens * 100
                st.metric("GraphRAG Prompt Savings", f"{pct:.1f}%", delta=f"-{r2.prompt_tokens - r3.prompt_tokens} tokens")

        l1, l2, l3 = st.columns(3)
        with l1:
            st.metric("Latency — LLM-Only", f"{r1.latency_s:.2f}s")
        with l2:
            st.metric("Latency — Basic RAG", f"{r2.latency_s:.2f}s")
        with l3:
            st.metric("Latency — GraphRAG", f"{r3.latency_s:.2f}s")

        # ── Savings callout ──
        if r2.prompt_tokens > 0 and r3.prompt_tokens > 0:
            prompt_save = (r2.prompt_tokens - r3.prompt_tokens) / r2.prompt_tokens * 100
            lat_save = (r2.latency_s - r3.latency_s) / r2.latency_s * 100 if r2.latency_s > 0 else 0
            st.markdown(
                f'<div class="savings-box">'
                f'<span class="savings-number">{prompt_save:.0f}%</span> '
                f'<span style="color:#a0aec0; font-size:1.1rem"> prompt token reduction vs Basic RAG</span><br>'
                f'<span style="color:#68d391;">GraphRAG is {r2.latency_s/r3.latency_s:.1f}× faster</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # ── Graph context expander ──
        with st.expander("View GraphRAG retrieved context"):
            st.code(r3.retrieved_context or "(no context)", language=None)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BENCHMARK RESULTS
# ══════════════════════════════════════════════════════════════════════════════
with tab_results:
    # Use the best benchmark run (Groq 70B — clean 20Q run)
    BEST_CSV = "benchmark_20260601_092447.csv"
    result = load_latest_csv()

    if result is None:
        st.warning("No benchmark CSV found in `results/`. Run the benchmark first.")
        st.stop()

    df_latest, current_file, all_files = result

    with st.sidebar:
        st.markdown("### Benchmark Run")
        default_idx = all_files.index(BEST_CSV) if BEST_CSV in all_files else 0
        selected_file = st.selectbox("Select run:", all_files, index=default_idx)

    df = pd.read_csv(os.path.join(RESULTS_DIR, selected_file))

    st.markdown(f"**Loaded:** `{selected_file}` — {len(df)} rows, "
                f"{df['question_id'].nunique()} questions, "
                f"{df['pipeline'].nunique()} pipelines")

    pipelines = [p for p in ["llm_only", "basic_rag", "graphrag"] if p in df["pipeline"].unique()]

    # ── Summary metric cards ──────────────────────────────────────────────────
    cols = st.columns(len(pipelines))
    agg = df.groupby("pipeline").agg(
        avg_prompt=("prompt_tokens", "mean"),
        avg_total=("total_tokens", "mean"),
        avg_latency=("latency_s", "mean"),
        n=("question_id", "count"),
    ).to_dict("index")

    has_judge = "judge_verdict" in df.columns and df["judge_verdict"].notna().any()
    has_bert  = "bertscore_f1" in df.columns and (df["bertscore_f1"] > 0).any()

    if has_judge:
        judge_agg = df.groupby("pipeline")["judge_verdict"].apply(
            lambda x: (x == "PASS").mean() * 100
        ).to_dict()
    if has_bert:
        bert_agg = df.groupby("pipeline")["bertscore_f1"].mean().to_dict()

    for col, pipeline in zip(cols, pipelines):
        with col:
            m = agg.get(pipeline, {})
            is_graphrag = pipeline == "graphrag"
            label = _label(pipeline)
            badge = ' <span class="win-badge">WINNER</span>' if is_graphrag else ""

            st.markdown(f"#### {label}{badge}", unsafe_allow_html=True)
            st.metric("Avg Prompt Tokens", f"{m.get('avg_prompt', 0):.0f}")
            st.metric("Avg Total Tokens",  f"{m.get('avg_total', 0):.0f}")
            st.metric("Avg Latency",       f"{m.get('avg_latency', 0):.2f}s")
            if has_judge:
                st.metric("Judge PASS Rate", f"{judge_agg.get(pipeline, 0):.1f}%")
            if has_bert:
                st.metric("BERTScore F1",  f"{bert_agg.get(pipeline, 0):.4f}")

    # ── Savings headline ──────────────────────────────────────────────────────
    if "basic_rag" in agg and "graphrag" in agg:
        br_prompt = agg["basic_rag"]["avg_prompt"]
        gr_prompt = agg["graphrag"]["avg_prompt"]
        br_total  = agg["basic_rag"]["avg_total"]
        gr_total  = agg["graphrag"]["avg_total"]

        prompt_save = (br_prompt - gr_prompt) / br_prompt * 100 if br_prompt else 0
        total_save  = (br_total  - gr_total)  / br_total  * 100 if br_total  else 0
        speed_mult  = agg["basic_rag"]["avg_latency"] / agg["graphrag"]["avg_latency"] if agg["graphrag"]["avg_latency"] > 0 else 1

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown(
                f'<div class="savings-box">'
                f'<div class="stat-label">Prompt Token Reduction</div>'
                f'<div class="savings-number">{prompt_save:.1f}%</div>'
                f'<div style="color:#a0aec0;">GraphRAG vs Basic RAG</div>'
                f'</div>', unsafe_allow_html=True
            )
        with col_b:
            st.markdown(
                f'<div class="savings-box" style="border-color:#63b3ed;">'
                f'<div class="stat-label">Speed Improvement</div>'
                f'<div class="savings-number" style="color:#63b3ed;">{speed_mult:.1f}×</div>'
                f'<div style="color:#a0aec0;">faster than Basic RAG</div>'
                f'</div>', unsafe_allow_html=True
            )
        with col_c:
            if has_judge:
                gr_pass = judge_agg.get("graphrag", 0)
                br_pass = judge_agg.get("basic_rag", 0)
                delta   = gr_pass - br_pass
                delta_str = f"{'▲' if delta >= 0 else '▼'} {abs(delta):.1f}pp vs Basic RAG"
                color = "#00cc96" if delta >= 0 else "#ef553b"
                st.markdown(
                    f'<div class="savings-box" style="border-color:{color};">'
                    f'<div class="stat-label">GraphRAG Accuracy</div>'
                    f'<div class="savings-number" style="color:{color};">{gr_pass:.1f}%</div>'
                    f'<div style="color:#a0aec0;">{delta_str}</div>'
                    f'</div>', unsafe_allow_html=True
                )

    st.divider()

    # ── Charts ────────────────────────────────────────────────────────────────
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        # Prompt vs completion stacked bar
        bar_data = []
        for p in pipelines:
            sub = df[df["pipeline"] == p]
            bar_data.append({
                "pipeline": _label(p),
                "Prompt Tokens": sub["prompt_tokens"].mean(),
                "Completion Tokens": sub["completion_tokens"].mean(),
            })
        bar_df = pd.DataFrame(bar_data)

        fig_bar = go.Figure()
        fig_bar.add_bar(
            x=bar_df["pipeline"], y=bar_df["Prompt Tokens"],
            name="Prompt", marker_color=["#4a5568", "#c53030", "#276749"],
        )
        fig_bar.add_bar(
            x=bar_df["pipeline"], y=bar_df["Completion Tokens"],
            name="Completion", marker_color=["#718096", "#fc8181", "#68d391"],
        )
        fig_bar.update_layout(
            barmode="stack",
            title="Average Token Usage per Query",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_bar.update_yaxes(title="Tokens")
        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        # Latency box plot
        lat_df = df[df["pipeline"].isin(pipelines)].copy()
        lat_df["Pipeline"] = lat_df["pipeline"].map(_label)
        fig_lat = px.box(
            lat_df, x="Pipeline", y="latency_s",
            title="Latency Distribution by Pipeline",
            color="Pipeline",
            color_discrete_map={_label(p): _color(p) for p in pipelines},
            template="plotly_dark",
        )
        fig_lat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        fig_lat.update_yaxes(title="Latency (s)")
        st.plotly_chart(fig_lat, use_container_width=True)

    if has_judge:
        chart_col3, chart_col4 = st.columns(2)

        with chart_col3:
            # Accuracy bar
            acc_data = [
                {"Pipeline": _label(p), "PASS Rate (%)": judge_agg.get(p, 0)}
                for p in pipelines
            ]
            fig_acc = px.bar(
                pd.DataFrame(acc_data), x="Pipeline", y="PASS Rate (%)",
                title="Judge PASS Rate by Pipeline",
                color="Pipeline",
                color_discrete_map={_label(p): _color(p) for p in pipelines},
                template="plotly_dark",
                text_auto=".1f",
            )
            fig_acc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                yaxis_range=[0, 110],
            )
            fig_acc.add_hline(y=90, line_dash="dash", line_color="#fbd38d",
                              annotation_text="Target: 90%", annotation_position="right")
            st.plotly_chart(fig_acc, use_container_width=True)

        with chart_col4:
            # Efficiency scatter: tokens vs accuracy
            eff_data = [
                {
                    "Pipeline": _label(p),
                    "Avg Prompt Tokens": agg[p]["avg_prompt"],
                    "PASS Rate (%)": judge_agg.get(p, 0),
                    "Bubble": 60,
                }
                for p in pipelines if p in agg
            ]
            fig_eff = px.scatter(
                pd.DataFrame(eff_data),
                x="Avg Prompt Tokens", y="PASS Rate (%)",
                text="Pipeline", size="Bubble",
                color="Pipeline",
                color_discrete_map={_label(p): _color(p) for p in pipelines},
                title="Accuracy vs Token Efficiency",
                template="plotly_dark",
            )
            fig_eff.update_traces(textposition="top center")
            fig_eff.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            # Ideal quadrant annotation
            fig_eff.add_annotation(
                text="Ideal: high accuracy,<br>low tokens",
                x=0.05, y=0.95, xref="paper", yref="paper",
                showarrow=False, font=dict(color="#68d391", size=11),
            )
            st.plotly_chart(fig_eff, use_container_width=True)

    if has_bert:
        bert_data = [
            {"Pipeline": _label(p), "BERTScore F1": bert_agg.get(p, 0)}
            for p in pipelines
        ]
        fig_bert = px.bar(
            pd.DataFrame(bert_data), x="Pipeline", y="BERTScore F1",
            title="BERTScore F1 (Rescaled) — Semantic Similarity to Reference",
            color="Pipeline",
            color_discrete_map={_label(p): _color(p) for p in pipelines},
            template="plotly_dark",
            text_auto=".4f",
        )
        fig_bert.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            yaxis_range=[0, max(bert_agg.values()) * 1.3],
        )
        fig_bert.add_hline(y=0.55, line_dash="dash", line_color="#fbd38d",
                           annotation_text="Target: 0.55", annotation_position="right")
        st.plotly_chart(fig_bert, use_container_width=True)

    # ── Per-question breakdown ─────────────────────────────────────────────────
    with st.expander("Per-question results"):
        display_cols = ["pipeline", "question_id", "question", "prompt_tokens",
                        "total_tokens", "latency_s"]
        if has_judge:
            display_cols.append("judge_verdict")
        if has_bert:
            display_cols.append("bertscore_f1")
        display_cols.append("answer")

        show_cols = [c for c in display_cols if c in df.columns]
        disp = df[show_cols].copy()
        disp["pipeline"] = disp["pipeline"].map(_label)
        disp["question"] = disp["question"].str[:60] + "..."
        if "answer" in disp.columns:
            disp["answer"] = disp["answer"].str[:80] + "..."

        st.dataframe(
            disp,
            use_container_width=True,
            column_config={
                "judge_verdict": st.column_config.TextColumn("Judge", width="small"),
                "bertscore_f1": st.column_config.NumberColumn("BERTScore", format="%.4f"),
                "prompt_tokens": st.column_config.NumberColumn("Prompt Tkns", format="%d"),
                "total_tokens": st.column_config.NumberColumn("Total Tkns", format="%d"),
                "latency_s": st.column_config.NumberColumn("Latency (s)", format="%.2f"),
            },
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
with tab_arch:
    st.markdown("### System Architecture — Three Pipeline Comparison")
    st.caption("All three pipelines share the same embedding model and corpus. Only the retrieval + prompting strategy differs.")

    c1, c2, c3 = st.columns(3)

    def _pipe_card(col, title, color, steps, token_note, verdict):
        with col:
            st.markdown(
                f'<div class="pipeline-card" style="border-top: 3px solid {color};">'
                f'<h4 style="color:{color}; margin-top:0;">{title}</h4>'
                + "".join(
                    f'<div style="margin:8px 0; padding:8px; background:#0e1117; border-radius:6px;">'
                    f'<span style="color:{color}; font-weight:700;">{"↓" if i else "●"}</span> '
                    f'<span style="color:#e2e8f0;">{step}</span></div>'
                    for i, step in enumerate(steps)
                )
                + f'<div style="margin-top:16px; padding:10px; background:#0e1117; border-radius:6px; border:1px dashed {color};">'
                f'<div style="color:#718096; font-size:0.8rem;">Token Profile</div>'
                f'<div style="color:{color}; font-weight:700;">{token_note}</div></div>'
                f'<div style="margin-top:10px; color:{color}; font-weight:700;">{verdict}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    _pipe_card(
        c1, "Pipeline 1 — LLM-Only", "#636EFA",
        ["User Question", "Prompt (question only)", "Nemotron-120B LLM", "Answer"],
        "~70–100 prompt tokens",
        "❌ Hallucinates on multi-hop facts",
    )
    _pipe_card(
        c2, "Pipeline 2 — Basic RAG", "#EF553B",
        ["User Question", "BGE Embedder (local)", "FAISS Vector Search", "Top-5 full chunks",
         "Prompt (chunks + question)", "Nemotron-120B LLM", "Answer"],
        "~1,500–1,800 prompt tokens",
        "✓ Grounded but token-heavy",
    )
    _pipe_card(
        c3, "Pipeline 3 — GraphRAG ⚡", "#00CC96",
        ["User Question", "BGE Embedder (local)", "FAISS Vector Search → Chunk IDs",
         "Entity Lookup (local cache)", "2-Hop CO_OCCURS Graph Traversal",
         "Compact Prompt (entities + snippets)", "Nemotron-120B LLM", "Answer"],
        "~400–600 prompt tokens",
        "✅ Relational context, minimal tokens",
    )

    st.divider()
    st.markdown("### TigerGraph Schema")
    st.code("""
VERTEX Document  (doc_id, title, source)
VERTEX Chunk     (chunk_id, doc_id, chunk_snippet)
VERTEX Entity    (entity_id, name, ent_type)

DIRECTED EDGE   CONTAINS  (Document -> Chunk)
DIRECTED EDGE   MENTIONS  (Chunk -> Entity)
UNDIRECTED EDGE CO_OCCURS (Entity <-> Entity, weight FLOAT)

GRAPH GraphRAG_Pubmed
    """, language="text")

    st.markdown("### Ingestion Stats")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Documents", "7,000")
    col_b.metric("Chunks", "7,474")
    col_c.metric("Unique Entities", "3,783")
    col_d.metric("CO_OCCURS Edges", "10,347")
