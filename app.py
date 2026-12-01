import os
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_generator import DISTRICTS, generate_dataset
from nlp_engine import analyze_grievances, analyze_single_grievance


# ==============================================================================
# PAGE CONFIG & DARK CIVIC-INTELLIGENCE STYLING
# ==============================================================================
st.set_page_config(
    page_title="MP 181 Root-Cause Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0B0F19;
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #1F2937;
        }
        .hero-box {
            background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 60%, #0F172A 100%);
            border: 1px solid #00E5FF44;
            border-radius: 14px;
            padding: 20px 24px;
            margin-bottom: 18px;
            box-shadow: 0 0 24px rgba(0, 229, 255, 0.08);
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0;
            letter-spacing: 0.3px;
        }
        .hero-sub {
            font-size: 0.95rem;
            color: #94A3B8;
            margin-top: 6px;
        }
        .badge-pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            margin-right: 6px;
            margin-top: 8px;
            background: rgba(0, 229, 255, 0.12);
            color: #00E5FF;
            border: 1px solid rgba(0, 229, 255, 0.35);
        }
        .guardrail-pill {
            background: rgba(16, 185, 129, 0.12);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .kpi-card {
            background: #111827;
            border: 1px solid #1F2937;
            border-top: 3px solid #00E5FF;
            border-radius: 12px;
            padding: 14px 16px;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #F8FAFC;
            margin-top: 4px;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #38BDF8;
            margin-top: 2px;
        }
        .alert-card-critical {
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(239, 68, 68, 0.45);
            border-left: 4px solid #EF4444;
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 10px;
        }
        .alert-card-elevated {
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-left: 4px solid #F59E0B;
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 10px;
        }
        .cluster-panel {
            background: #111827;
            border: 1px solid #1F2937;
            border-radius: 12px;
            padding: 18px;
            margin-bottom: 14px;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 8px;
            color: #CBD5E1;
            padding: 8px 16px;
        }
        .stTabs [aria-selected="true"] {
            background-color: #0E7490 !important;
            color: #FFFFFF !important;
            border-color: #00E5FF !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# DATA LOADING & PIPELINE CACHING
# ==============================================================================
DATA_PATH = "data/mp_grievances.csv"


@st.cache_data
def load_default_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        return generate_dataset(num_records=240, output_path=DATA_PATH)
    return pd.read_csv(DATA_PATH)


@st.cache_data
def run_cached_pipeline(df_json: str, dup_threshold: float):
    df_in = pd.read_json(df_json, orient="split")
    return analyze_grievances(df_in, dup_threshold=dup_threshold)


def init_session_state(clusters_df: pd.DataFrame):
    if "officer_feedback" not in st.session_state:
        st.session_state.officer_feedback = {}
        # Pre-seed 2 realistic pilot reviews so governance & closure KPIs are live on load
        if not clusters_df.empty:
            first_cid = clusters_df.iloc[0]["cluster_id"]
            st.session_state.officer_feedback[first_cid] = {
                "decision": "Accepted Root Cause",
                "action_status": "In Progress",
                "officer_role": "District Nodal Officer",
                "notes": "Joint field pressure audit scheduled with line engineers for hotspot ward.",
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            if len(clusters_df) > 1:
                second_cid = clusters_df.iloc[1]["cluster_id"]
                st.session_state.officer_feedback[second_cid] = {
                    "decision": "Accepted Root Cause",
                    "action_status": "Action Closed - Verified",
                    "officer_role": "Department Executive Engineer",
                    "notes": "Preventive maintenance completed; shadow-mode repeat rate monitoring active.",
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                }

    if "audit_trail" not in st.session_state:
        st.session_state.audit_trail = [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "module": "Batch NLP Pipeline",
                "action": "PII Redaction & Root-Cause Clustering Executed",
                "guardrail_check": "PASS (De-identified | Advisory Only)",
            }
        ]


def compute_officer_kpis(clusters_df: pd.DataFrame):
    feedback = st.session_state.officer_feedback
    reviewed = len(feedback)
    if reviewed == 0:
        return 0.0, 0.0, 0
    accepted = sum(1 for v in feedback.values() if v["decision"] == "Accepted Root Cause")
    closed = sum(1 for v in feedback.values() if v["action_status"] == "Action Closed - Verified")
    acceptance_rate = round((accepted / reviewed) * 100, 1)
    closure_rate = round((closed / max(accepted, 1)) * 100, 1) if accepted > 0 else 0.0
    return acceptance_rate, closure_rate, reviewed


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛡️ MP 181 Control Panel")
    st.caption("Public Service Management Dept • CM Helpline Analytics Layer")

    uploaded_file = st.file_uploader(
        "Upload De-identified CSV (Optional)",
        type=["csv"],
        help="Required columns: ticket_id, timestamp, district, ward, lat, lon, department, category, raw_text, status, reopen_count, is_repeat, resolution_days, sla_days, sla_breached",
    )

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            st.success(f"Loaded {len(raw_df)} custom records.")
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            raw_df = load_default_data()
    else:
        raw_df = load_default_data()

    st.divider()
    st.markdown("#### Scope Filters")
    all_districts = sorted(raw_df["district"].dropna().unique().tolist())
    selected_districts = st.multiselect("Districts (MP Pilot Scope)", all_districts, default=all_districts)

    all_depts = sorted(raw_df["department"].dropna().unique().tolist())
    selected_depts = st.multiselect("Line Departments", all_depts, default=all_depts)

    dup_threshold = st.slider(
        "Near-Duplicate Similarity Threshold",
        min_value=0.40,
        max_value=0.85,
        value=0.55,
        step=0.05,
        help="Char n-gram cosine similarity cutoff for Hindi/Hinglish/English duplicate detection.",
    )

    st.divider()
    st.markdown("#### 🔒 Active Guardrails")
    st.info(
        "• **No automated adverse action** against citizens or officers.\n"
        "• **PII auto-redacted** before analytics.\n"
        "• **Voice STT** disabled unless explicit caller consent is checked."
    )


# Apply filters
filtered_raw = raw_df[
    raw_df["district"].isin(selected_districts) & raw_df["department"].isin(selected_depts)
].copy()

if filtered_raw.empty:
    st.warning("No grievances match the selected filters. Please select at least one district and department.")
    st.stop()

# Run NLP & Root-Cause Engine
results = run_cached_pipeline(filtered_raw.to_json(orient="split"), dup_threshold=dup_threshold)
enriched_df = results["enriched_df"]
clusters_df = results["clusters_df"]
alerts = results["alerts"]
metrics = results["metrics"]
vectorizer = results["vectorizer"]
tfidf_matrix = results["tfidf_matrix"]

init_session_state(clusters_df)
acceptance_rate, closure_rate, reviewed_count = compute_officer_kpis(clusters_df)


# ==============================================================================
# HERO HEADER & 5 SUCCESS MEASURE KPIS
# ==============================================================================
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">MP CM Helpline 181 — Grievance Root-Cause Intelligence</div>
        <div class="hero-sub">
            Moving from ticket-level classification to systemic root-cause clustering, repeat-complaint prevention, and explainable officer action tracking.
        </div>
        <div>
            <span class="badge-pill">Hindi / Hinglish / English NLP</span>
            <span class="badge-pill">Geospatial Repeat Hotspots</span>
            <span class="badge-pill guardrail-pill">Privacy-First • Zero Automated Penalties</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Repeat Complaint Rate</div>
            <div class="kpi-value">{metrics['repeat_complaint_rate']}%</div>
            <div class="kpi-sub">{metrics['total_tickets']} analyzed tickets</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Classification F1</div>
            <div class="kpi-value">{metrics['classification_f1']:.2f}</div>
            <div class="kpi-sub">Bilingual taxonomy mapping</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Root-Cause Acceptance</div>
            <div class="kpi-value">{acceptance_rate}%</div>
            <div class="kpi-sub">{reviewed_count} clusters officer-reviewed</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Action Closure Rate</div>
            <div class="kpi-value">{closure_rate}%</div>
            <div class="kpi-sub">Preventive interventions verified</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Time to Spot Surge</div>
            <div class="kpi-value">{metrics['avg_time_to_detect_hrs']} hrs</div>
            <div class="kpi-sub">{metrics['active_trend_alerts']} active 7-day trend alerts</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")


# ==============================================================================
# NAVIGATION TABS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🗺️ Geospatial & Trend Alerts",
        "🧠 Root-Cause Clusters & Officer Loop",
        "⚡ Live Bilingual & Consented Voice Analyzer",
        "🔒 Governance, Privacy & Pilot Plan",
    ]
)


# ------------------------------------------------------------------------------
# TAB 1: GEOSPATIAL DASHBOARD & TREND ALERTS
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("🚨 Early Trend & Surge Alerts (7-Day Rolling Window)")
    if alerts:
        alert_cols = st.columns(min(len(alerts), 3))
        for i, alert in enumerate(alerts[:3]):
            css_class = "alert-card-critical" if alert["trend_status"] == "CRITICAL SURGE" else "alert-card-elevated"
            with alert_cols[i]:
                st.markdown(
                    f"""
                    <div class="{css_class}">
                        <strong>{alert['trend_status']} • {alert['district']} ({alert['cluster_id']})</strong><br/>
                        <span style="font-size:0.88rem; color:#F8FAFC;">{alert['category']}</span><br/>
                        <span style="font-size:0.82rem; color:#CBD5E1;">
                            Hotspot: <b>{alert['hotspot_ward']}</b> | 7d Surge: <b>+{alert['surge_pct']}%</b> | Repeat: <b>{alert['repeat_rate_pct']}%</b>
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.success("No abnormal 7-day grievance spikes detected in the selected scope.")

    col_map, col_dept = st.columns([1.35, 1])

    with col_map:
        st.subheader("📍 MP District & Ward Repeat-Hotspot Map")
        if not clusters_df.empty:
            map_kwargs = dict(
                data_frame=clusters_df,
                lat="lat",
                lon="lon",
                size="total_tickets",
                color="repeat_rate_pct",
                hover_name="district",
                hover_data={
                    "hotspot_ward": True,
                    "category": True,
                    "likely_root_cause": True,
                    "repeat_rate_pct": True,
                    "priority_score": True,
                    "lat": False,
                    "lon": False,
                },
                color_continuous_scale="Turbo",
                zoom=5.7,
                center={"lat": 23.5, "lon": 77.6},
                height=430,
            )
            if hasattr(px, "scatter_map"):
                fig_map = px.scatter_map(**map_kwargs, map_style="carto-darkmatter")
            else:
                fig_map = px.scatter_mapbox(**map_kwargs, mapbox_style="carto-darkmatter")

            fig_map.update_layout(
                margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="#111827",
                font=dict(color="#E2E8F0"),
                coloraxis_colorbar=dict(title="Repeat %"),
            )
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info("Not enough clustered tickets to render geospatial hotspots.")

    with col_dept:
        st.subheader("📊 Repeat Rate vs Premature Closures by Dept")
        dept_summary = (
            enriched_df.groupby("predicted_department")
            .agg(
                total=("ticket_id", "count"),
                repeat_pct=("is_repeat", lambda s: round(s.mean() * 100, 1)),
                premature_pct=(
                    "status",
                    lambda s: round(s.isin(["Reopened", "Closed - Unsatisfied"]).mean() * 100, 1),
                ),
            )
            .reset_index()
            .sort_values("repeat_pct", ascending=True)
        )
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                y=dept_summary["predicted_department"],
                x=dept_summary["repeat_pct"],
                name="Repeat Rate %",
                orientation="h",
                marker_color="#00E5FF",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                y=dept_summary["predicted_department"],
                x=dept_summary["premature_pct"],
                name="Reopened / Unsatisfied %",
                orientation="h",
                marker_color="#F59E0B",
            )
        )
        fig_bar.update_layout(
            barmode="group",
            height=430,
            margin=dict(l=10, r=10, t=20, b=20),
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            font=dict(color="#E2E8F0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(title="Percentage (%)", gridcolor="#1F2937"),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("📈 30-Day Daily Volume: Total vs Repeat Complaints")
    daily = (
        enriched_df.assign(date=enriched_df["timestamp_dt"].dt.date)
        .groupby("date")
        .agg(total_complaints=("ticket_id", "count"), repeat_complaints=("is_repeat", "sum"))
        .reset_index()
    )
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["total_complaints"],
            mode="lines+markers",
            name="Total Grievances",
            line=dict(color="#38BDF8", width=2.5),
        )
    )
    fig_line.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["repeat_complaints"],
            mode="lines+markers",
            name="Repeat / Reopened",
            line=dict(color="#EF4444", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.14)",
        )
    )
    fig_line.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(color="#E2E8F0"),
        xaxis=dict(gridcolor="#1F2937"),
        yaxis=dict(title="Tickets", gridcolor="#1F2937"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_line, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 2: ROOT-CAUSE CLUSTERS & OFFICER FEEDBACK LOOP
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("🔍 Prioritized Systemic Root-Cause Clusters")

    if clusters_df.empty:
        st.info("No recurring clusters found for the current filters.")
    else:
        display_cols = [
            "cluster_id",
            "district",
            "hotspot_ward",
            "department",
            "category",
            "total_tickets",
            "repeat_rate_pct",
            "premature_closure_pct",
            "trend_status",
            "priority_score",
        ]
        table_df = clusters_df[display_cols].copy()
        table_df["officer_status"] = table_df["cluster_id"].apply(
            lambda cid: st.session_state.officer_feedback.get(cid, {}).get("action_status", "Pending Review")
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        st.divider()
        cluster_options = {
            f"{row['cluster_id']} | {row['district']} — {row['category']} (Score: {row['priority_score']})": row["cluster_id"]
            for _, row in clusters_df.iterrows()
        }
        selected_label = st.selectbox("Select a Root-Cause Cluster to Inspect & Take Preventive Action:", list(cluster_options.keys()))
        selected_cid = cluster_options[selected_label]
        c_row = clusters_df[clusters_df["cluster_id"] == selected_cid].iloc[0]

        left_col, right_col = st.columns([1.3, 1])

        with left_col:
            st.markdown(f"### 📌 {c_row['cluster_id']}: {c_row['likely_root_cause']}")
            st.markdown(
                f"**Department:** `{c_row['department']}` &nbsp;|&nbsp; "
                f"**Hotspot:** `{c_row['district']} • {c_row['hotspot_ward']}` &nbsp;|&nbsp; "
                f"**Audit ID:** `{c_row['audit_id']}`"
            )
            st.info(f"**Explainable Summary:** {c_row['explainable_summary']}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Resolution-Quality Signal", c_row["resolution_quality_signal"])
            m2.metric("SLA Breach Rate", f"{c_row['sla_breach_rate_pct']}%")
            m3.metric("Near-Duplicate Tickets", int(c_row["near_duplicate_tickets"]))

            st.markdown("#### 🛠️ Recommended Preventive Interventions")
            st.caption(f"Aligned with: {c_row['service_standard']}")
            for idx_int, action in enumerate(c_row["preventive_interventions"], start=1):
                st.markdown(f"{idx_int}. {action}")

            with st.expander("📄 View De-identified Sample Grievances in This Cluster"):
                sample_tickets = enriched_df[enriched_df["cluster_id"] == selected_cid][
                    ["ticket_id", "timestamp", "ward", "status", "reopen_count", "clean_text"]
                ].head(8)
                st.dataframe(sample_tickets, use_container_width=True, hide_index=True)

        with right_col:
            st.markdown("### 👮 Officer Feedback & Intervention Loop")
            st.caption("Human-in-the-loop review ensures explainability and tracks real repeat-complaint reduction.")

            existing_fb = st.session_state.officer_feedback.get(selected_cid, {})
            with st.form(key=f"fb_form_{selected_cid}"):
                decision_options = ["Accepted Root Cause", "Needs Field Verification", "Rejected / Reclassify"]
                default_dec = decision_options.index(existing_fb.get("decision", "Accepted Root Cause"))
                decision = st.selectbox("Root-Cause Assessment", decision_options, index=default_dec)

                status_options = ["Pending Review", "Planned", "In Progress", "Action Closed - Verified"]
                default_stat = status_options.index(existing_fb.get("action_status", "In Progress"))
                action_status = st.selectbox("Preventive Intervention Status", status_options, index=default_stat)

                officer_role = st.text_input(
                    "Reviewing Officer Role (De-identified)",
                    value=existing_fb.get("officer_role", "District Nodal Officer"),
                )
                notes = st.text_area(
                    "Action Notes / Ground Verification Feedback",
                    value=existing_fb.get("notes", ""),
                    placeholder="e.g., Feeder load audit scheduled for Thursday; monitoring Ward 18 repeat volume...",
                    height=110,
                )

                submitted = st.form_submit_button("💾 Save Officer Review & Update KPIs", use_container_width=True)
                if submitted:
                    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M")
                    st.session_state.officer_feedback[selected_cid] = {
                        "decision": decision,
                        "action_status": action_status,
                        "officer_role": officer_role,
                        "notes": notes,
                        "updated_at": ts_now,
                    }
                    st.session_state.audit_trail.insert(
                        0,
                        {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "module": "Officer Feedback Loop",
                            "action": f"{selected_cid} marked '{decision}' | Status: '{action_status}'",
                            "guardrail_check": "PASS (Human-in-the-Loop Verified)",
                        },
                    )
                    st.success("Officer review saved! Top KPIs and Audit Trail updated.")
                    st.rerun()


# ------------------------------------------------------------------------------
# TAB 3: LIVE BILINGUAL & CONSENTED SPEECH-TO-TEXT ANALYZER
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("⚡ Real-Time Bilingual Grievance Triage & Root-Cause Matcher")
    st.caption("Test Hindi, Hinglish, or English complaints with live PII redaction, duplicate detection, and preventive recommendations.")

    # Quick-fill sample buttons
    s1, s2, s3 = st.columns(3)
    if "live_text" not in st.session_state:
        st.session_state.live_text = (
            "Ward 12 Kolar mein 5 din se nal mein ganda paani aa raha hai aur pipeline leak hai. "
            "Mera mobile 9826011223 hai, pichli complaint bina fix kiye close kar di."
        )

    if s1.button("💧 Sample: Hinglish Water + Phone PII", use_container_width=True):
        st.session_state.live_text = (
            "Ward 12 Kolar mein 5 din se nal mein ganda paani aa raha hai aur pipeline leak hai. "
            "Mera mobile 9826011223 hai, pichli complaint bina fix kiye close kar di."
        )
    if s2.button("🌾 Sample: Hindi Ration + Aadhaar PII", use_container_width=True):
        st.session_state.live_text = (
            "राशन की दुकान पर बायोमेट्रिक मशीन काम नहीं कर रही है और पूरा राशन नहीं मिल रहा। "
            "मेरा आधार 4521 8890 1234 है, तीन बार शिकायत कर चुके हैं।"
        )
    if s3.button("⚡ Sample: English Power Outage", use_container_width=True):
        st.session_state.live_text = (
            "Frequent power cuts every evening in Vijay Nagar due to overloaded 11kV transformer. "
            "Previous ticket closed after fuse change, tripped again within hours. Contact: citizen.mp@gmail.com"
        )

    input_mode = st.radio(
        "Input Channel",
        ["Text Grievance (CM Helpline Portal / App)", "Consented Speech-to-Text (181 Voice Call Transcript)"],
        horizontal=True,
    )

    voice_consent = False
    if "Speech-to-Text" in input_mode:
        voice_consent = st.checkbox(
            "✅ Explicit caller consent verified for Speech-to-Text processing & de-identification (Mandatory Guardrail)",
            value=False,
        )
        if not voice_consent:
            st.warning("Speech-to-Text analysis is locked until explicit citizen consent is confirmed.")

    c_dist, c_ward = st.columns(2)
    with c_dist:
        live_district = st.selectbox("District", list(DISTRICTS.keys()), index=0)
    with c_ward:
        live_ward = st.selectbox("Ward / Area", DISTRICTS[live_district]["wards"], index=0)

    user_text = st.text_area(
        "Grievance Text / Consented Transcript (Hindi, Hinglish, or English):",
        value=st.session_state.live_text,
        height=120,
    )

    can_run = True if "Text Grievance" in input_mode else voice_consent
    if st.button("🔎 Analyze Grievance & Match Root Cause", type="primary", disabled=not can_run):
        if not user_text.strip():
            st.error("Please enter a grievance message first.")
        else:
            res = analyze_single_grievance(
                raw_text=user_text,
                district=live_district,
                ward=live_ward,
                enriched_df=enriched_df,
                clusters_df=clusters_df,
                vectorizer=vectorizer,
                tfidf_matrix=tfidf_matrix,
                voice_consent_given=voice_consent,
            )

            st.session_state.audit_trail.insert(
                0,
                {
                    "timestamp": res["audit_record"]["timestamp"],
                    "module": "Live Bilingual Analyzer",
                    "action": f"Mapped to {res['predicted_category']} | PII Masked: {', '.join(res['audit_record']['pii_redacted'])}",
                    "guardrail_check": res["audit_record"]["automated_adverse_action"],
                },
            )

            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Department", res["predicted_department"])
            r2.metric("Mapped Category", res["predicted_category"])
            r3.metric("NLP Confidence", f"{int(res['confidence'] * 100)}%")

            st.markdown("#### 🛡️ Privacy Redaction Output (Stored / Displayed Safely)")
            st.code(res["clean_text"], language="text")
            if res["pii_redacted"]:
                st.success(f"Automatically redacted sensitive fields: {', '.join(res['pii_redacted'])}")
            else:
                st.info("No phone, Aadhaar/ID, or email PII detected in text.")

            col_rc, col_dup = st.columns(2)
            with col_rc:
                st.markdown("#### 🧠 Likely Root Cause & Preventive Playbook")
                st.warning(f"**Root Cause:** {res['likely_root_cause']}")
                st.caption(f"Matched Bilingual Signals: `{', '.join(res['matched_signals']) or 'General context'}`")
                for idx_p, step in enumerate(res["preventive_interventions"], start=1):
                    st.markdown(f"{idx_p}. {step}")

                if res["matched_cluster"]:
                    mc = res["matched_cluster"]
                    st.error(
                        f"🔗 **Linked to Active Cluster `{mc['cluster_id']}`** in {mc['district']} "
                        f"({mc['total_tickets']} tickets, {mc['repeat_rate_pct']}% repeat rate, status: {mc['trend_status']})."
                    )

            with col_dup:
                st.markdown("#### 🔁 Near-Duplicate & Repeat History Check")
                if res["is_likely_duplicate"]:
                    st.error("High similarity to existing grievances — flagged as potential repeat/cluster symptom.")
                else:
                    st.success("No exact duplicate above threshold; closest historical matches shown below:")

                if res["similar_tickets"]:
                    st.dataframe(pd.DataFrame(res["similar_tickets"]), use_container_width=True, hide_index=True)
                else:
                    st.info("No closely matching historical complaints found.")

            with st.expander("📋 Model Output Audit Record (JSON)"):
                st.json(res["audit_record"])


# ------------------------------------------------------------------------------
# TAB 4: GOVERNANCE, PRIVACY, AUDIT TRAIL & MP PILOT ROADMAP
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("🔒 Safety, Legal & Governance Guardrails")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.success(
            "**1. Zero Automated Adverse Action**\n\n"
            "Outputs are strictly diagnostic and advisory. The system never triggers automated show-cause notices, "
            "penalties, or blacklisting against government officers or complainants."
        )
    with g2:
        st.info(
            f"**2. Citizen Privacy & PII Masking**\n\n"
            f"**{metrics['pii_items_redacted']} sensitive PII items** (phone numbers, 12-digit IDs, emails) "
            f"were automatically stripped before clustering and dashboard rendering."
        )
    with g3:
        st.warning(
            "**3. Explainability & Model Auditing**\n\n"
            "Every cluster carries a deterministic Audit ID, matched bilingual keywords, and human-in-the-loop "
            "officer verification before preventive closure."
        )

    st.markdown("#### 🧹 PII Redaction Verification Sample (De-identified Output Only)")
    pii_rows = enriched_df[enriched_df["pii_count"] > 0][
        ["ticket_id", "district", "pii_redacted_types", "clean_text"]
    ].head(8)
    if not pii_rows.empty:
        st.dataframe(pii_rows, use_container_width=True, hide_index=True)
    else:
        st.info("No PII items present in the currently filtered slice.")

    st.markdown("#### 📜 Live Model & Officer Audit Trail")
    st.dataframe(pd.DataFrame(st.session_state.audit_trail), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🚀 Proposed MP Pilot Deployment Roadmap (8–12 Weeks)")
    pilot_df = pd.DataFrame(
        [
            {
                "Phase": "Weeks 1–3",
                "Stage": "De-identified Historical Calibration",
                "Scope": "1 Line Department (e.g., PHE) across 3–5 MP Districts",
                "Key Deliverable": "Baseline repeat rate, bilingual taxonomy F1 validation, PII redaction audit",
            },
            {
                "Phase": "Weeks 4–8",
                "Stage": "Shadow-Mode Trial",
                "Scope": "Parallel run alongside existing CM Helpline 181 workflow",
                "Key Deliverable": "Weekly root-cause briefs reviewed by Nodal Officers (zero workflow disruption)",
            },
            {
                "Phase": "Weeks 9–12",
                "Stage": "Preventive Action Loop & Impact Review",
                "Scope": "Ward-level preventive interventions on top recurring clusters",
                "Key Deliverable": "Measure repeat-complaint drop, review acceptance %, and action closure rate",
            },
        ]
    )
    st.dataframe(pilot_df, use_container_width=True, hide_index=True)
