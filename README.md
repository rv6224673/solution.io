# 🛡️ MP CM Helpline 181 — Grievance Root-Cause Intelligence & Repeat-Complaint Prevention

**Track:** P1 — Best Software-Only Flagship (PromptWars x DevLinkHub)  
**Proposed Owner:** Public Service Management Department; CM Helpline 181; Line Departments (Madhya Pradesh)  
**Live App:** `[Live Demo Link Yahan Paste Karna]`

---

## 🎯 Problem Statement & Core Objective
Most existing grievance analytics systems stop at ticket-level classification. This solution builds a **root-cause intelligence and preventive-action analytics layer** designed to **reduce repeat and reopened complaints**, not merely sort tickets faster.

It shifts workflow visibility from **isolated tickets** to:
- **Systemic root-cause clusters** across districts, wards, and line departments
- **Repeat-location & premature-closure signals** (detecting tickets closed without resolving the underlying failure)
- **Early 7-day trend surge alerts** before local failures escalate
- **Explainable summaries & preventive officer playbooks** with a closed-loop review tracker

---

## 🧩 Technical Scope Implemented
| Capability | Implementation in This Prototype |
| :--- | :--- |
| **Hindi / Hinglish / English NLP** | Bilingual keyword & character n-gram (`char_wb`, 3–5) pipeline handling Devanagari Hindi, Hinglish, and English grievance text (`nlp_engine.py`). |
| **Consented Speech-to-Text Gate** | Live Analyzer includes a strict mandatory consent verification lock before processing voice transcripts. |
| **Taxonomy Mapping & F1 Evaluation** | Maps incoming grievances to MP line departments & categories and computes real-time weighted **Classification F1**. |
| **Duplicate / Near-Duplicate Detection** | TF-IDF character n-gram cosine similarity detects duplicate/near-duplicate filings across languages with an adjustable threshold. |
| **Geospatial Hotspot Dashboard** | Interactive Plotly dark-mode map & charts highlighting MP district/ward hotspots, repeat rates, and premature closures (`app.py`). |
| **Trend & Surge Alerts** | 7-day rolling window comparison flags `CRITICAL SURGE` and `ELEVATED SPIKE` clusters automatically. |
| **Explainable Summaries & Officer Loop** | Every cluster displays plain-language reasoning, matched text signals, service standards, and an interactive officer accept/reject + action-closure tracker. |

---

## 📊 Success Measures Tracked Live
1. **Classification F1** — Real-time weighted F1 score across bilingual taxonomy mapping.
2. **Repeat Complaint Rate** — Percentage of recurring/reopened grievances across districts and departments.
3. **Root-Cause Review Acceptance** — Live % of flagged root-cause clusters accepted by reviewing officers.
4. **Action Closure Rate** — Live % of accepted preventive interventions verified as closed.
5. **Time to Identify Emerging Issues** — Rolling 7-day surge detection window surfacing spikes early.

---

## 🔒 Safety, Legal & Governance Guardrails
- **No Automated Adverse Action:** Strictly advisory and diagnostic. The system never triggers automated penalties, show-cause notices, or adverse action against citizens or government officers.
- **Citizen Identity Protection & PII Redaction:** Automatically redacts phone numbers, 12-digit Aadhaar/govt IDs, and emails (`[REDACTED_PHONE]`, `[REDACTED_ID]`, `[REDACTED_EMAIL]`) before downstream analytics or display.
- **Auditability:** Deterministic Audit IDs per cluster plus a live Model & Officer Audit Trail logged in-app.

---

## 🚀 Proposed MP Pilot Plan (8–12 Weeks)
- **Weeks 1–3 (Calibration):** Run on de-identified historical data for **1 line department across 3–5 MP districts** to validate baseline repeat rates, bilingual F1, and PII redaction.
- **Weeks 4–8 (Shadow-Mode Trial):** Parallel run alongside existing CM Helpline 181 workflows, generating weekly root-cause briefs for Nodal Officers with zero workflow disruption.
- **Weeks 9–12 (Preventive Loop Evaluation):** Track repeat-complaint drop, officer review acceptance, and preventive action closure rates on top ward hotspots.

---

## 🗂️ Repository Structure
```text
mp-grievance-intelligence/
├── app.py               # Streamlit Geospatial & Officer-Loop Dashboard
├── nlp_engine.py        # PII Redaction, Bilingual NLP, Deduplication & Root-Cause Engine
├── data_generator.py    # Synthetic De-identified MP 181 Bilingual Dataset Generator
├── requirements.txt     # Python Dependencies
└── README.md            # Architecture, Guardrails & Pilot Documentation
