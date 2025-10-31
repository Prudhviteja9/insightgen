
# InsightGen — AI Business Copilot (Beginner Friendly)

Hi! This is your step-by-step project to build a Generative AI product that helps founders quickly understand their business.

We will build it in **small baby steps**. After each step, run the app and check the **Checkpoint**.

---

## 🎯 What We'll Build (MVP)
A simple Streamlit app that:
- Loads a sales CSV
- Shows basic KPIs and charts
- Has a chat box where you can type questions
- (Later) Adds Generative AI + RAG to answer questions with your data

---

## 🧱 Step 0 — Setup (once)
1) Install Python 3.10+
2) Open a terminal in this folder and create a virtual env:
```
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```
3) Install dependencies:
```
pip install -r requirements.txt
```

**Checkpoint:** `pip list` shows `streamlit`, `pandas`, and `plotly` installed with no errors.

---

## 🥚 Step 1 — Run the starter app
Start the app:
```
streamlit run app.py
```
Open the local URL Streamlit shows you (usually http://localhost:8501).

**You should see:**
- App title and sidebar
- File uploader (already loaded with `data/sample_sales.csv`)
- Top KPIs (Revenue, Orders, AOV)
- A sales line chart
- A simple "Ask a question" box (returns a friendly stub answer)

**Checkpoint:** If you see the dashboard and a chart, Step 1 is done.

---

## 🐣 Step 2 — Improve the dashboard
- Add a date filter
- Add a category filter
- Add a bar chart for top products by revenue

(There are TODOs inside `app.py` to guide you.)

**Checkpoint:** Filters update the KPIs and charts when changed.

---

## 🐥 Step 3 — Add a tiny "insights" generator (rule-based)
Before we use big LLMs, let's add some simple Python rules that print insights like:
- "Revenue grew vs last month"
- "Top category is Indoor Plants"

(There are TODOs inside `app.py` under `generate_rule_based_insights`.)

**Checkpoint:** The app shows 2–3 short insights that look reasonable.

---

## 🐓 Step 4 — (Optional) Add Generative AI
When you are ready to use an LLM:
1) Copy `.env.example` → `.env`
2) Put your API key in `.env` (e.g., `OPENAI_API_KEY=sk-...`)
3) Uncomment the OpenAI section in `app.py`
4) Ask questions in the chat — the LLM will answer using the data summary

**Checkpoint:** You get a natural-language answer that references your data summary.

---

## 🧠 Coming Next (RAG over your CSVs)
- Create a vector store (Chroma)
- Create embeddings for text summaries of your tables
- Retrieve top matches and inject as context to the LLM

We'll do this after Steps 1–4 are working.

---

## 🧪 Test Data (already included)
- `data/sample_sales.csv` — fake e‑commerce transactions
- `data/sample_reviews.csv` — fake product review snippets

---

## 🆘 Troubleshooting
- If Streamlit won't start, ensure the virtualenv is activated and dependencies installed.
- If the chart is empty, check that the CSV has rows and the date column is parsed.
- If OpenAI errors, ensure `.env` exists and your key is valid, and your internet works.

Enjoy building! 🚀
