# 💊 PharmaLead AI

> **AI-powered pharmaceutical lead management and opportunity acceleration platform**  
> Built for a 24-hour hackathon · Synthetic B2B data only · Zero patient / PHI data

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app.streamlit.app)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-15%20passed-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 🚀 Live Demo

**→ [Open PharmaLead AI on Streamlit Cloud](https://your-app.streamlit.app)**  
*(replace the link above after you deploy — see the Deploy section below)*

---

## ✨ Five Core Features

| # | Feature | What it does |
|---|---------|-------------|
| 1 | **Explainable AI Lead Scoring** | Rule-based score + Scikit-learn Logistic Regression. Every score shows *why* (factor breakdown). Reports `is_trained=False` honestly when history is insufficient. |
| 2 | **Intelligent Territory & Workload Assignment** | Matches leads to reps by region, therapeutic area, cold-chain certification, and live capacity. Auto-assign button + manual override with full audit log. |
| 3 | **AI Opportunity Rescue Copilot** | Flags stalled deals, generates step-by-step rescue plans. Works 100% offline (rule-based fallback). Optional Gemini/OpenAI upgrade via `.env`. |
| 4 | **Smart Duplicate Lead Detection** | TF-IDF + difflib similarity on company name, phone, and email. Adjustable threshold slider. Side-by-side merge cards with safe soft-archive. |
| 5 | **Predictive Analytics Dashboard** | Live KPIs, pipeline stage breakdown, 30/60/90-day conversion forecast, rep utilization — all computed from live SQLite. No fake hardcoded numbers. |

---

## 🗂 Project Structure

```
PHARMA LEAD AI HACK/
├── app.py                    # Streamlit entry point
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── .streamlit/
│   └── config.toml           # Theme & server config
├── src/
│   ├── config.py             # Settings (reads from .env)
│   ├── models.py             # Dataclasses & validators
│   ├── database/
│   │   ├── db.py             # SQLite schema + all CRUD helpers
│   │   └── seed.py           # Idempotent synthetic data seeder
│   ├── services/
│   │   ├── scoring.py        # Feature 1: AI lead scoring
│   │   ├── assignment.py     # Feature 2: territory assignment
│   │   ├── rescue_copilot.py # Feature 3: opportunity rescue
│   │   ├── deduplication.py  # Feature 4: duplicate detection
│   │   └── analytics.py      # Feature 5: dashboard analytics
│   └── ui/
│       ├── components.py     # Shared CSS, badges, headers
│       ├── dashboard_view.py # Feature 5 UI
│       ├── intake_view.py    # Lead intake form
│       ├── pipeline_view.py  # Features 1 & 3 UI
│       ├── territory_view.py # Feature 2 UI
│       └── duplicates_view.py# Feature 4 UI
├── data/                     # SQLite DB lives here (auto-created)
└── tests/                    # 15 pytest tests (all passing)
```

---

## 🛠 Local Installation

### 1 · Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/pharmalead-ai.git
cd pharmalead-ai
```

### 2 · Create a virtual environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3 · Install dependencies
```bash
pip install -r requirements.txt
```

### 4 · Configure environment (optional)
```bash
# Copy the template
cp .env.example .env     # macOS/Linux
copy .env.example .env   # Windows
```

Edit `.env` to optionally enable the LLM Rescue Copilot:
```env
# Leave LLM_PROVIDER=none to use the free offline fallback
LLM_PROVIDER=gemini          # or: openai
LLM_API_KEY=your-key-here
```

### 5 · Launch the app
```bash
streamlit run app.py
```

The app auto-seeds the SQLite database on first launch. No manual setup needed.

### 6 · Run tests
```bash
python -m pytest tests -v
# Expected: 15 passed
```

---

## ☁️ Deploy to Streamlit Community Cloud (Free)

> Deploy in under 5 minutes — no server, no cost.

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "Initial PharmaLead AI commit"
git remote add origin https://github.com/YOUR_USERNAME/pharmalead-ai.git
git push -u origin main
```

### Step 2 — Connect Streamlit Cloud
1. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub
2. Click **"New app"**
3. Select your repo → branch `main` → main file `app.py`
4. Click **"Deploy"** — it installs dependencies and starts automatically

### Step 3 — Add secrets (optional — for LLM Copilot)
In Streamlit Cloud → your app → **Settings → Secrets**, paste:
```toml
LLM_PROVIDER = "gemini"
LLM_API_KEY = "your-key-here"
DUPLICATE_THRESHOLD = "0.72"
STALL_DAYS_THRESHOLD = "14"
```

> **Note:** The SQLite database is ephemeral on Streamlit Cloud (resets on each app restart). This is perfect for a demo — the app auto-seeds fresh synthetic data every time.

---

## 👥 Team

| Member | Role | Owns |
|--------|------|------|
| **Member 1** | Frontend & Dashboard | `src/ui/`, `src/ui/dashboard_view.py`, UI/UX styling |
| **Member 2** | AI / ML & Lead Intelligence | `src/services/scoring.py`, `src/services/rescue_copilot.py`, `src/services/deduplication.py` |
| **Member 3** | Database, Backend & Integration | `src/database/`, `src/services/assignment.py`, `src/services/analytics.py`, `app.py` |

---

## 🏗 Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit 1.67+ |
| AI / ML | Scikit-learn (Logistic Regression), TF-IDF, difflib |
| Database | SQLite 3 (via Python `sqlite3`) |
| Data | Pandas 2.2+ |
| LLM (optional) | Google Gemini API or OpenAI API |
| Config | python-dotenv |
| Testing | pytest (15 tests) |

---

## 🔒 Data & Privacy

- **100% synthetic B2B corporate data** — no real patients, no PHI, no HIPAA-regulated data
- API keys are never hardcoded — environment variables only
- The SQLite DB is local / ephemeral. The optional LLM Copilot sends prompts to its configured provider.
- The HubSpot widget script loads on every page and may collect visitor activity according to your HubSpot settings. Confirm your privacy notice and consent requirements before publishing.

---

## 📄 License

MIT © 2024 PharmaLead AI Hackathon Team
