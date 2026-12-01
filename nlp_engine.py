
import re
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity


# Bilingual (Hindi + Hinglish + English) taxonomy lexicon & preventive intervention knowledge base
TAXONOMY_RULES = {
    "Public Health Engineering (PHE)": {
        "category": "Water Supply Disruption",
        "keywords": [
            "water", "paani", "pani", "nal", "pipeline", "pipe", "leakage", "leak",
            "tanker", "pressure", "valve", "drinking", "ganda", "mitti",
            "पानी", "पाइपलाइन", "नल", "सप्लाई", "प्रेशर", "गंदा"
        ],
        "root_cause_hypothesis": "Aging Distribution Pipeline Leakage & Low Overhead Tank Pressure",
        "root_cause_signals": "High repeat/reopen rate coupled with pressure-drop and contamination keywords in contiguous wards.",
        "preventive_interventions": [
            "Conduct ultrasonic leak detection & pressure-audit along the affected ward's feeder pipeline.",
            "Replace corroded sluice valves and schedule preventive pipeline flushing instead of ad-hoc tanker dispatch.",
            "Introduce post-repair water quality & pressure check before marking 181 tickets as resolved."
        ],
        "policy_guardrail": "Advisory infrastructure workflow only — no automated adverse action against field staff or complainants."
    },
    "MPMKVVCL / Energy Department": {
        "category": "Frequent Power Outage & Voltage Fluctuation",
        "keywords": [
            "power", "electricity", "bijli", "voltage", "transformer", "feeder",
            "trip", "tripped", "outage", "fuse", "light", "motor", "fault",
            "बिजली", "ट्रांसफार्मर", "फॉल्ट", "वोल्टेज", "फीडर"
        ],
        "root_cause_hypothesis": "Overloaded 11kV Feeder & Unbalanced Distribution Transformer",
        "root_cause_signals": "Clustered evening outages and repeated fuse-replacement closures that relapse within 24 hours.",
        "preventive_interventions": [
            "Perform peak-hour load balancing (7 PM–10 PM) and thermal scanning on the recurring distribution transformer.",
            "Augment transformer capacity or bifurcate the overloaded 11kV feeder segment.",
            "Require 48-hour feeder stability verification before closing repeat outage tickets."
        ],
        "policy_guardrail": "Preventive grid-maintenance recommendation only — human engineer review mandatory."
    },
    "Food & Civil Supplies": {
        "category": "PDS Ration Distribution Failure",
        "keywords": [
            "ration", "pds", "e-pos", "epos", "pos", "biometric", "fingerprint",
            "wheat", "fair price", "dealer", "stock", "quota", "dukan",
            "राशन", "बायोमेट्रिक", "दुकान", "मशीन", "कोटा"
        ],
        "root_cause_hypothesis": "e-POS Biometric Authentication Failure & Delayed Monthly Stock Sync",
        "root_cause_signals": "Repeated authentication failures and portal stock-sync mismatches concentrated at specific Fair Price Shops.",
        "preventive_interventions": [
            "Deploy OTP/iris fallback authentication and calibrate e-POS biometric sensors at flagged FPS clusters.",
            "Pre-sync monthly district allocation ledgers 72 hours prior to distribution window opening.",
            "Send proactive SMS alerts to beneficiaries with confirmed FPS stock availability and operating hours."
        ],
        "policy_guardrail": "Operational support & system-sync fix — no automated license suspension or punitive action."
    },
    "Urban Administration & Development": {
        "category": "Solid Waste & Drainage Blockage",
        "keywords": [
            "kachra", "garbage", "waste", "drain", "drainage", "nali", "silt",
            "safai", "smell", "mosquito", "choked", "van", "gaadi", "karmchari",
            "कचरा", "नाली", "सफाई", "जाम", "गंदगी"
        ],
        "root_cause_hypothesis": "Missed Door-to-Door Waste Collection Route & Pre-Monsoon Drain Siltation",
        "root_cause_signals": "Recurring sanitation complaints with premature/mismatched closure signals along specific ward beats.",
        "preventive_interventions": [
            "Audit GPS route adherence of door-to-door waste collection vans for skipped lanes.",
            "Schedule mechanized desilting and grating installation at recurring choke points.",
            "Enable geo-tagged before/after verification photos tied to ward coordinates to prevent misclosed tickets."
        ],
        "policy_guardrail": "Route optimization & preventive sanitation scheduling — no automated officer penalties."
    },
    "Public Works Department (PWD)": {
        "category": "Road Damage & Waterlogging",
        "keywords": [
            "road", "pothole", "potholes", "gaddhe", "sadak", "waterlogging",
            "patch", "patchwork", "trench", "cable", "kichad", "khod", "accident",
            "सड़क", "गड्ढे", "मरम्मत", "खुदाई", "जलभराव"
        ],
        "root_cause_hypothesis": "Poor Sub-Base Patchwork & Uncoordinated Utility Trench Cutting",
        "root_cause_signals": "High repeat complaints on the same arterial corridor caused by short-lived patchwork and open utility cuts.",
        "preventive_interventions": [
            "Enforce inter-departmental 'Dig-Once' utility trench coordination before resurfacing arterial roads.",
            "Replace temporary cold-mix patching with full sub-base compaction and side-drain slope correction.",
            "Flag stretches with >3 repeat tickets in 30 days for structural engineering inspection."
        ],
        "policy_guardrail": "Engineering prioritization advisory — reviewed by PWD executive engineers."
    },
    "Revenue Department": {
        "category": "Land Record & Mutation Delay",
        "keywords": [
            "namantaran", "mutation", "khasra", "patwari", "tehsil", "land",
            "bhumi", "record", "digitization", "verification", "pending",
            "नामांतरण", "खसरा", "भूमि", "तहसील", "लंबित"
        ],
        "root_cause_hypothesis": "Pending Patwari Verification & Missing Khasra Digitization Sync",
        "root_cause_signals": "Long SLA breaches (>15 days) and stalled 'under process' statuses at tehsil verification queues.",
        "preventive_interventions": [
            "Organize targeted ward/tehsil revenue camps to clear batched Khasra verification backlogs.",
            "Enable automated stage-wise citizen status notifications (Patwari -> Tehsildar -> Portal Sync).",
            "Provide pre-submission document checklists to prevent repeat rejections due to missing annexures."
        ],
        "policy_guardrail": "Workflow bottleneck resolution only — no automated disciplinary tracking."
    },
}


# Compiled PII patterns (order matters: Aadhaar 12-digit before 10-digit phone)
PII_PATTERNS = [
    ("AADHAAR", re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")),
    ("PHONE", re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
]


def redact_pii(text: str) -> Tuple[str, List[str]]:
    """Redact sensitive citizen PII and return (redacted_text, list_of_redacted_types)."""
    if not isinstance(text, str):
        return "", []

    redacted = text
    found_types: List[str] = []

    for label, pattern in PII_PATTERNS:
        if pattern.search(redacted):
            found_types.append(label)
            redacted = pattern.sub(f"[REDACTED_{label}]", redacted)

    return redacted, found_types


def map_taxonomy(text: str) -> Tuple[str, str, float, List[str]]:
    """Map Hindi/Hinglish/English grievance text to department & category with explainable signals."""
    if not isinstance(text, str) or not text.strip():
        return "General Administration", "Uncategorized Grievance", 0.0, []

    lowered = text.lower()
    scores: Dict[str, Tuple[int, List[str]]] = {}

    for dept, info in TAXONOMY_RULES.items():
        matched = [kw for kw in info["keywords"] if kw in lowered]
        scores[dept] = (len(matched), matched)

    best_dept = max(scores, key=lambda d: scores[d][0])
    best_count, best_matches = scores[best_dept]

    if best_count == 0:
        return "General Administration", "General Public Service Issue", 0.35, []

    total_hits = sum(c for c, _ in scores.values())
    confidence = round(min(0.98, 0.55 + (best_count / max(1, total_hits)) * 0.40), 2)
    category = TAXONOMY_RULES[best_dept]["category"]
    return best_dept, category, confidence, best_matches[:6]


def process_grievance_dataframe(df: pd.DataFrame, dup_threshold: float = 0.52) -> pd.DataFrame:
    """Run PII redaction, bilingual taxonomy mapping, and duplicate/near-duplicate detection."""
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")

    # 1. PII Redaction & Audit Flags
    redacted_texts = []
    pii_tags = []
    pii_detected_flags = []

    for txt in work["raw_text"].fillna(""):
        clean_txt, tags = redact_pii(txt)
        redacted_texts.append(clean_txt)
        pii_tags.append(", ".join(tags) if tags else "None")
        pii_detected_flags.append(len(tags) > 0)

    work["clean_text"] = redacted_texts
    work["pii_redacted_types"] = pii_tags
    work["pii_detected"] = pii_detected_flags

    # 2. Bilingual Taxonomy Mapping
    pred_depts, pred_cats, confidences, matched_kws = [], [], [], []
    for txt in work["clean_text"]:
        d, c, conf, kws = map_taxonomy(txt)
        pred_depts.append(d)
        pred_cats.append(c)
        confidences.append(conf)
        matched_kws.append(", ".join(kws) if kws else "semantic-fallback")

    work["predicted_department"] = pred_depts
    work["predicted_category"] = pred_cats
    work["nlp_confidence"] = confidences
    work["explainable_keywords"] = matched_kws

    # 3. Duplicate & Near-Duplicate Detection using char n-gram TF-IDF (robust for Hindi + Hinglish + English)
    n = len(work)
    if n >= 2:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        tfidf_matrix = vectorizer.fit_transform(work["clean_text"].fillna(""))
        sim_matrix = cosine_similarity(tfidf_matrix)
        np.fill_diagonal(sim_matrix, 0.0)

        max_sims = sim_matrix.max(axis=1)
        nearest_idx = sim_matrix.argmax(axis=1)
        work["max_similarity"] = np.round(max_sims, 3)
        work["is_near_duplicate"] = work["max_similarity"] >= dup_threshold
        work["nearest_ticket_id"] = [
            work.iloc[idx]["ticket_id"] if sim >= dup_threshold else "Unique"
            for idx, sim in zip(nearest_idx, max_sims)
        ]
    else:
        work["max_similarity"] = 0.0
        work["is_near_duplicate"] = False
        work["nearest_ticket_id"] = "Unique"

    # 4. Resolution-quality signal (premature/unsatisfactory closure or repeated SLA failure)
    work["low_quality_resolution_signal"] = (
        work["status"].isin(["Reopened", "Closed - Unsatisfied"])
        | (work["reopen_count"] >= 1)
        | (work["sla_breached"].astype(bool))
    )

    return work


def extract_root_cause_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tickets into actionable root-cause clusters with trend alerts and preventive plans."""
    if df.empty:
        return pd.DataFrame()

    now = df["timestamp"].max()
    recent_cutoff = now - timedelta(days=7)
    prior_cutoff = now - timedelta(days=21)

    clusters = []
    grouped = df.groupby(["district", "predicted_department"], dropna=False)

    cluster_num = 1
    for (district, dept), grp in grouped:
        total_tickets = len(grp)
        if total_tickets < 3:
            continue

        repeat_count = int(grp["is_repeat"].sum())
        repeat_rate = round((repeat_count / total_tickets) * 100, 1)
        near_dup_count = int(grp["is_near_duplicate"].sum())
        low_qual_rate = round((grp["low_quality_resolution_signal"].sum() / total_tickets) * 100, 1)
        avg_reopens = round(grp["reopen_count"].mean(), 2)
        sla_breach_rate = round((grp["sla_breached"].astype(bool).sum() / total_tickets) * 100, 1)

        # Hotspot ward identification
        top_ward = grp["ward"].mode().iloc[0] if not grp["ward"].mode().empty else "Multiple Wards"
        top_ward_share = round((grp["ward"] == top_ward).mean() * 100, 1)

        # Trend / Surge Detection (Last 7 days vs Weekly baseline over prior 14 days)
        recent_7d = int((grp["timestamp"] >= recent_cutoff).sum())
        prior_14d = int(((grp["timestamp"] < recent_cutoff) & (grp["timestamp"] >= prior_cutoff)).sum())
        weekly_baseline = max(1.0, prior_14d / 2.0)
        surge_ratio = round(recent_7d / weekly_baseline, 2)

        if surge_ratio >= 1.5 and recent_7d >= 4:
            trend_alert = "CRITICAL SURGE"
        elif surge_ratio >= 1.15 or repeat_rate >= 45.0:
            trend_alert = "ELEVATED REPEAT RISK"
        else:
            trend_alert = "STABLE MONITOR"

        # Priority score (0-100) emphasizing repeat prevention over raw ticket count
        priority_score = round(
            min(
                100.0,
                (repeat_rate * 0.42)
                + (low_qual_rate * 0.28)
                + (min(surge_ratio, 3.0) * 10.0)
                + (min(total_tickets, 40) * 0.5),
            ),
            1,
        )

        # Top explainable keywords from cluster
        all_kws = []
        for kw_str in grp["explainable_keywords"].dropna():
            all_kws.extend([k.strip() for k in kw_str.split(",") if k.strip() and k.strip() != "semantic-fallback"])
        top_kws = pd.Series(all_kws).value_counts().head(5).index.tolist() if all_kws else ["recurring-service-issue"]

        rule_info = TAXONOMY_RULES.get(
            dept,
            {
                "category": "General Public Service Issue",
                "root_cause_hypothesis": "Localized Service Delivery Bottleneck",
                "root_cause_signals": "Repeated tickets concentrated in overlapping timeframe.",
                "preventive_interventions": ["Review recurring ticket logs and schedule preventive field audit."],
                "policy_guardrail": "Human-in-the-loop review required.",
            },
        )

        explainable_summary = (
            f"Cluster detected in **{district} ({top_ward}, {top_ward_share}% share)** with **{total_tickets} tickets** "
            f"({repeat_rate}% repeat rate, {low_qual_rate}% low-quality/reopened resolution signal). "
            f"Last 7 days recorded **{recent_7d} complaints** ({surge_ratio}x baseline). "
            f"Primary linguistic signals: `{', '.join(top_kws)}`."
        )

        # Simulated time-to-detect emerging pattern (hours from 3rd cluster ticket)
        sorted_ts = grp["timestamp"].sort_values()
        if len(sorted_ts) >= 3:
            ttd_hours = max(4.0, round((sorted_ts.iloc[2] - sorted_ts.iloc[0]).total_seconds() / 3600.0, 1))
        else:
            ttd_hours = 12.0

        clusters.append(
            {
                "cluster_id": f"RC-{cluster_num:03d}",
                "district": district,
                "hotspot_ward": top_ward,
                "ward_concentration_pct": top_ward_share,
                "department": dept,
                "category": rule_info["category"],
                "root_cause": rule_info["root_cause_hypothesis"],
                "ticket_count": total_tickets,
                "recent_7d_count": recent_7d,
                "surge_ratio": surge_ratio,
                "trend_alert": trend_alert,
                "repeat_rate_pct": repeat_rate,
                "near_duplicate_count": near_dup_count,
                "low_quality_signal_pct": low_qual_rate,
                "avg_reopens": avg_reopens,
                "sla_breach_pct": sla_breach_rate,
                "priority_score": priority_score,
                "time_to_detect_hrs": min(ttd_hours, 72.0),
                "top_signals": ", ".join(top_kws),
                "explainable_summary": explainable_summary,
                "preventive_interventions": rule_info["preventive_interventions"],
                "policy_guardrail": rule_info["policy_guardrail"],
                "lat": round(grp["lat"].mean(), 5),
                "lon": round(grp["lon"].mean(), 5),
            }
        )
        cluster_num += 1

    clusters_df = pd.DataFrame(clusters)
    if not clusters_df.empty:
        clusters_df = clusters_df.sort_values("priority_score", ascending=False).reset_index(drop=True)
    return clusters_df


def compute_evaluation_metrics(df: pd.DataFrame, clusters_df: pd.DataFrame, feedback_log: List[Dict]) -> Dict[str, float]:
    """Compute official P1 success measures: Classification F1, Repeat Rate, Time-to-Detect, Acceptance & Closure."""
    if df.empty:
        return {
            "classification_f1": 0.0,
            "repeat_complaint_rate": 0.0,
            "avg_time_to_detect_hrs": 0.0,
            "root_cause_acceptance_rate": 0.0,
            "action_closure_rate": 0.0,
            "pii_redaction_count": 0,
        }

    # Classification F1 (Taxonomy mapping accuracy against ground truth department)
    y_true = df["department"].astype(str)
    y_pred = df["predicted_department"].astype(str)
    clf_f1 = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 3)

    repeat_rate = round(float(df["is_repeat"].mean() * 100), 1)
    avg_ttd = round(float(clusters_df["time_to_detect_hrs"].mean()), 1) if not clusters_df.empty else 0.0
    pii_count = int(df["pii_detected"].sum())

    if feedback_log:
        accepted = sum(1 for item in feedback_log if item["decision"] in ["Accepted - Intervention Scheduled", "Action Completed & Verified"])
        closed = sum(1 for item in feedback_log if item["decision"] == "Action Completed & Verified")
        acceptance_rate = round((accepted / len(feedback_log)) * 100, 1)
        closure_rate = round((closed / len(feedback_log)) * 100, 1)
    else:
        acceptance_rate = 0.0
        closure_rate = 0.0

    return {
