# app.py — InsightGen: Auto Analysis + AI (Any CSV)
# - SBERT (CPU) + scikit-learn KNN retrieval
# - OpenAI answers (optional) with version checks for httpx
# - Diagnostics in sidebar

import os
import re
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

# ======== OpenAI key embedded here (LOCAL DEV ONLY) ========
OPENAI_API_KEY   = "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"   # <-- put your real key here
OPENAI_MODEL     = "gpt-4o-mini"
OPENAI_EMB_MODEL = "text-embedding-3-small"
# ===========================================================

# ---- Embeddings / Retrieval (pure-Python; no C++ build tools required) ----
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

# Try importing OpenAI SDK
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OpenAI = None
    OPENAI_AVAILABLE = False

# Try importing httpx to validate version (OpenAI uses it under the hood)
try:
    import httpx
    HTTPX_VERSION = httpx.__version__
except Exception:
    httpx = None
    HTTPX_VERSION = "not-installed"

# ================== App Setup ==================
load_dotenv()
st.set_page_config(page_title="InsightGen — Auto Analysis + AI (Any CSV)", layout="wide")
st.title("🧠 InsightGen — Auto Analysis + AI (Any CSV)")
st.caption("Upload any CSV → auto KPIs & charts → ask questions in natural language (RAG grounded in your data).")
st.sidebar.caption(f"Interpreter: {sys.executable}")

# ================== Column heuristics ==================
NUM_ID_LIKE = {"id","order_id","invoice_id","txn_id","transaction_id","index"}
PRICE_LIKE  = {"price","unit_price","unitprice","sale_price","item_price","amount_each"}
QTY_LIKE    = {"qty","quantity","units","count","item_quantity"}
REV_LIKE    = {"revenue","sales","total","order_total","item_total","subtotal","grand total","gross sales","amount"}
COST_LIKE   = {"cost","cogs","cost_of_goods","purchase_cost","unit_cost"}
PROFIT_LIKE = {"profit","margin","net_income","net"}
DATE_LIKE   = {"date","order_date","created_at","invoice_date","purchase date","purchasedate","timestamp","datetime"}
CAT_LIKE    = {"category","product_category","class","group","segment","type","brand","department"}
PROD_LIKE   = {"product_name","product","title","item_name","sku","asin_title","sku name","item"}

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())

def find_col(cols, candidates):
    low = [norm(c) for c in cols]
    for cand in candidates:
        if cand in low:
            return cols[low.index(cand)]
    return None

def detect_columns(df: pd.DataFrame):
    cols = df.columns.tolist()
    return dict(
        date     = find_col(cols, DATE_LIKE),
        order_id = find_col(cols, NUM_ID_LIKE),
        product  = find_col(cols, PROD_LIKE),
        category = find_col(cols, CAT_LIKE),
        revenue  = find_col(cols, REV_LIKE),
        cost     = find_col(cols, COST_LIKE),
        profit   = find_col(cols, PROFIT_LIKE),
        price    = find_col(cols, PRICE_LIKE),
        qty      = find_col(cols, QTY_LIKE),
    )

def cast_dates(df, col):
    if col and col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

def to_numeric_safe(s):
    return pd.to_numeric(s, errors="coerce")

def best_metric(df):
    if "revenue" in df.columns: return "revenue"
    if "profit"  in df.columns: return "profit"
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols: return None
    sums = df[num_cols].apply(pd.to_numeric, errors="coerce").sum().sort_values(ascending=False)
    return sums.index[0]

def best_dimension(df):
    preferred = [c for c in ["category","product_name"] if c in df.columns]
    for p in preferred:
        u = df[p].nunique(dropna=True)
        if 2 <= u <= 50: return p
    for c in df.columns:
        if df[c].dtype == "object" or pd.api.types.is_categorical_dtype(df[c]):
            u = df[c].nunique(dropna=True)
            if 2 <= u <= 50: return c
    return None

def quick_insights(df, metric, date_col, dim_col):
    tips = []
    if metric and df[metric].notna().any():
        total = to_numeric_safe(df[metric]).sum()
        moneyish = ("revenue" in metric) or ("profit" in metric)
        tips.append(f"Total **{metric}**: **${total:,.0f}**" if moneyish else f"Total **{metric}**: **{total:,.2f}**")
    if date_col and metric:
        d = df[[date_col, metric]].dropna().copy()
        if not d.empty:
            d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
            d["month"]  = d[date_col].dt.to_period("M")
            m = d.groupby("month")[metric].sum().sort_index()
            if len(m) >= 2:
                last, prev = m.iloc[-1], m.iloc[-2]
                growth = (last - prev) / prev * 100 if prev != 0 else np.nan
                if np.isfinite(growth):
                    arrow = "⬆️" if growth >= 0 else "⬇️"
                    tips.append(f"{arrow} **MoM {metric}**: **{growth:.1f}%**")
    if dim_col and metric:
        grp = df.groupby(dim_col)[metric].sum().sort_values(ascending=False)
        if len(grp) >= 1:
            tips.append(f"🏆 Top **{dim_col}** by **{metric}**: **{grp.index[0]}**")
    return tips[:5]

def df_to_chunks(d: pd.DataFrame, max_rows=8):
    """Turn the filtered dataframe into compact text chunks for retrieval."""
    texts = []
    d = d.copy()
    nums = d.select_dtypes(include=[np.number]).describe().to_string()
    texts.append("NUMERIC SUMMARY:\n" + nums)

    if "date" in d.columns:
        d["__month__"] = pd.to_datetime(d["date"], errors="coerce").dt.to_period("M").astype(str)
        for k, part in d.groupby("__month__"):
            head = part.head(max_rows).to_dict(orient="records")
            texts.append(f"MONTH {k} SAMPLE ROWS: {head}")
    elif "category" in d.columns:
        for k, part in d.groupby("category"):
            head = part.head(max_rows).to_dict(orient="records")
            texts.append(f"CATEGORY {k} SAMPLE ROWS: {head}")
    else:
        head = d.head(5).to_dict(orient="records")
        texts.append(f"SAMPLE ROWS: {head}")
    return texts

# ================== Data Upload ==================
left = st.sidebar
left.header("📁 Data")
uploaded = left.file_uploader("Upload a CSV (≤ 200MB)", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV to begin. Try your Amazon/Shopify export or any sales file.")
    st.stop()

df = pd.read_csv(uploaded)
st.success(f"Loaded **{uploaded.name}** with **{df.shape[0]:,} rows** and **{df.shape[1]} columns**.")

# ================== Auto-detect + Compute ==================
det = detect_columns(df)

left.subheader("🧭 Optional: Column Mapper")
cols = df.columns.tolist()
def pick(label, auto):
    return left.selectbox(label, ["(auto)"] + cols, index=0), auto

date_pick,     date_auto     = pick("Date", det["date"])
orderid_pick,  orderid_auto  = pick("Order ID", det["order_id"])
product_pick,  product_auto  = pick("Product", det["product"])
category_pick, category_auto = pick("Category", det["category"])
revenue_pick,  revenue_auto  = pick("Revenue/Total", det["revenue"])
cost_pick,     cost_auto     = pick("Cost/COGS", det["cost"])
profit_pick,   profit_auto   = pick("Profit/Margin", det["profit"])
price_pick,    price_auto    = pick("Unit Price", det["price"])
qty_pick,      qty_auto      = pick("Quantity", det["qty"])

# Standardize columns for the app
name_map = {}
if (date_pick     != "(auto)" and date_pick     in cols) or det["date"]:     name_map[date_pick or det["date"]]         = "date"
if (orderid_pick  != "(auto)" and orderid_pick  in cols) or det["order_id"]: name_map[orderid_pick or det["order_id"]]  = "order_id"
if (product_pick  != "(auto)" and product_pick  in cols) or det["product"]:  name_map[product_pick or det["product"]]    = "product_name"
if (category_pick != "(auto)" and category_pick in cols) or det["category"]: name_map[category_pick or det["category"]]  = "category"
if (revenue_pick  != "(auto)" and revenue_pick  in cols) or det["revenue"]:  name_map[revenue_pick or det["revenue"]]    = "revenue"
if (cost_pick     != "(auto)" and cost_pick     in cols) or det["cost"]:     name_map[cost_pick or det["cost"]]          = "cost"
if (profit_pick   != "(auto)" and profit_pick   in cols) or det["profit"]:   name_map[profit_pick or det["profit"]]      = "profit"
if (price_pick    != "(auto)" and price_pick    in cols) or det["price"]:    name_map[price_pick or det["price"]]        = "unit_price"
if (qty_pick      != "(auto)" and qty_pick      in cols) or det["qty"]:      name_map[qty_pick or det["qty"]]            = "qty"
df = df.rename(columns={k: v for k, v in name_map.items() if k})

# Types & computed columns
if "date" in df.columns: cast_dates(df, "date")
if "revenue" not in df.columns and {"unit_price", "qty"}.issubset(df.columns):
    df["revenue"] = to_numeric_safe(df["unit_price"]) * to_numeric_safe(df["qty"])
if "profit" not in df.columns and {"revenue","cost"}.issubset(df.columns):
    df["profit"] = to_numeric_safe(df["revenue"]) - to_numeric_safe(df["cost"])

# ================== Targets & Filters ==================
metric_default = best_metric(df)
dim_default    = best_dimension(df)

st.sidebar.subheader("🎯 Analysis Target")
metric = st.sidebar.selectbox(
    "Metric (numeric)",
    [metric_default] + [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != metric_default] if metric_default else
    [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
)
dimension = st.sidebar.selectbox(
    "Dimension (category)",
    [dim_default] + [c for c in df.columns if (df[c].dtype == "object" or pd.api.types.is_categorical_dtype(df[c])) and c != dim_default] if dim_default else
    [c for c in df.columns if (df[c].dtype == "object" or pd.api.types.is_categorical_dtype(df[c]))],
)

st.sidebar.subheader("🔎 Filters")
work = df.copy()
if "date" in work.columns:
    min_d = pd.to_datetime(work["date"]).min()
    max_d = pd.to_datetime(work["date"]).max()
    start, end = st.sidebar.date_input("Date range", value=(min_d, max_d))
    mask = (work["date"] >= pd.to_datetime(start)) & (work["date"] <= pd.to_datetime(end))
    work = work.loc[mask]
if dimension in work.columns:
    opts = ["(All)"] + sorted([str(x) for x in work[dimension].dropna().unique().tolist()])[:500]
    pick = st.sidebar.selectbox(f"{dimension} filter", opts)
    if pick != "(All)":
        work = work[work[dimension].astype(str) == pick]

# ================== KPIs & Charts ==================
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows", f"{len(work):,}")
m2.metric("Numeric cols", f"{work.select_dtypes(include=[np.number]).shape[1]}")
m3.metric("Metric", metric or "—")
if "date" in work.columns and work["date"].notna().any():
    dmin, dmax = pd.to_datetime(work["date"]).min(), pd.to_datetime(work["date"]).max()
    m4.metric("Date span", f"{dmin.date()} → {dmax.date()}")
else:
    m4.metric("Date span", "—")

if metric:
    total_metric = to_numeric_safe(work[metric]).sum()
    moneyish = "revenue" in metric or "profit" in metric
    st.metric(f"Total {metric}", f"${total_metric:,.0f}" if moneyish else f"{total_metric:,.2f}")

st.divider()
if "date" in work.columns and metric:
    ts = work.dropna(subset=["date"]).copy()
    ts["date"] = pd.to_datetime(ts["date"], errors="coerce")
    daily = ts.groupby(pd.Grouper(key="date", freq="D"))[metric].sum().reset_index()
    st.plotly_chart(px.line(daily, x="date", y=metric, title=f"{metric} over time"), use_container_width=True)
if dimension in work.columns and metric:
    topn = work.groupby(dimension)[metric].sum().sort_values(ascending=False).head(20).reset_index()
    st.plotly_chart(px.bar(topn, x=dimension, y=metric, title=f"Top {dimension} by {metric}"), use_container_width=True)

with st.expander("🧠 Auto-insights"):
    for tip in quick_insights(work, metric, "date" if "date" in work.columns else None, dimension if dimension in work.columns else None):
        st.write("•", tip)

with st.expander("🔍 Preview (first 10 rows)"):
    st.dataframe(work.head(10))

st.divider()

# ================== RAG (SBERT + scikit-learn KNN) ==================
st.subheader("🔮 AI Q&A (grounded in your CSV)")

colA, colB = st.columns(2)
use_openai = colA.toggle("Use OpenAI for answers", value=bool(OPENAI_API_KEY))
use_openai_embed = colB.toggle("Use OpenAI for embeddings", value=False)

# --- Diagnostics (why OpenAI may be off) ---
diag = [
    f"use_openai toggle: {use_openai}",
    f"OPENAI_AVAILABLE (import ok): {OPENAI_AVAILABLE}",
    f"OPENAI_API_KEY loaded: {bool(OPENAI_API_KEY)}",
    f"httpx version: {HTTPX_VERSION}",
]
if OPENAI_AVAILABLE:
    try:
        import openai as _oa
        diag.append(f"openai module path: {_oa.__file__}")
    except Exception as _e:
        diag.append(f"openai import error: {type(_e).__name__}: {_e}")

with st.sidebar.expander("⚙️ AI status"):
    for d in diag:
        st.write("•", d)

# Helpful guard: httpx 0.28+ breaks with older OpenAI releases (proxies -> proxy)
def httpx_is_incompatible(ver: str) -> bool:
    try:
        parts = [int(x) for x in ver.split(".")[:2]]
        major, minor = parts[0], parts[1]
        return (major == 0 and minor >= 28)
    except Exception:
        return False

if use_openai and OPENAI_AVAILABLE and OPENAI_API_KEY and httpx and httpx_is_incompatible(HTTPX_VERSION):
    st.error(
        "Your httpx is **{0}** which is incompatible with this OpenAI version. "
        "Run: `python -m pip install \"httpx==0.27.2\"` in the same venv, then restart."
        .format(HTTPX_VERSION)
    )

if use_openai and not OPENAI_AVAILABLE:
    st.error("`openai` package not installed in this venv. Run: python -m pip install openai==1.52.2")
if use_openai and OPENAI_AVAILABLE and not OPENAI_API_KEY:
    st.error("`OPENAI_API_KEY` is empty. Edit app.py (OPENAI_API_KEY='sk-...') and restart.")

# Prepare embedding function (force CPU to avoid meta-tensor error on Windows/Conda)
if "embedder_name" not in st.session_state or st.session_state.get("use_openai_embed") != use_openai_embed:
    if use_openai_embed and OPENAI_AVAILABLE and OPENAI_API_KEY:
        client_for_embed = OpenAI(api_key=OPENAI_API_KEY)
        emb_model = OPENAI_EMB_MODEL
        def embed(texts):
            resp = client_for_embed.embeddings.create(model=emb_model, input=texts)
            return np.array([e.embedding for e in resp.data], dtype="float32")
        st.session_state["embedder_name"] = "openai"
    else:
        sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        def embed(texts):
            return sbert.encode(texts, device="cpu", normalize_embeddings=False, show_progress_bar=False)
        st.session_state["embedder_name"] = "sbert"
    st.session_state["embed_fn"] = embed
    st.session_state["use_openai_embed"] = use_openai_embed

embed = st.session_state["embed_fn"]

# Build/rebuild vector index when data/filter changes
def ensure_index(current_df):
    texts = df_to_chunks(current_df)
    need = (
        "knn" not in st.session_state
        or st.session_state.get("last_rows") != len(current_df)
        or st.session_state.get("last_cols") != tuple(current_df.columns)
        or st.session_state.get("last_hash") != hash(pd.util.hash_pandas_object(current_df, index=False).sum())
        or st.session_state.get("last_embedder") != st.session_state["embedder_name"]
    )
    if need:
        vecs = embed(texts)
        vecs = normalize(vecs)  # cosine similarity via normalized dot
        knn = NearestNeighbors(n_neighbors=min(5, len(texts)), metric="cosine").fit(vecs)
        st.session_state.update({
            "texts": texts,
            "vecs": vecs,
            "knn": knn,
            "last_rows": len(current_df),
            "last_cols": tuple(current_df.columns),
            "last_hash": hash(pd.util.hash_pandas_object(current_df, index=False).sum()),
            "last_embedder": st.session_state["embedder_name"],
        })
    return st.session_state["knn"], st.session_state["texts"]

knn, corpus_texts = ensure_index(work)

q = st.text_input("Ask about this dataset (e.g., 'Top category last month?' or 'Why did profit drop in July?')")
if st.button("Answer with AI"):
    if not q.strip():
        st.warning("Please type a question.")
    else:
        qv = embed([q])
        qv = normalize(qv)
        distances, idxs = knn.kneighbors(qv, n_neighbors=min(5, len(corpus_texts)))
        contexts = [corpus_texts[i] for i in idxs[0]]
        context_snippet = "\n\n".join(contexts)

        system = (
            "You are a careful business analyst. "
            "Answer ONLY using the provided dataset context. "
            "If the answer is not clearly supported by the context, say 'I don’t know based on the data provided.' "
            "Be concise and use bullet points where helpful."
        )
        user_prompt = f"Question: {q}\n\nCONTEXT FROM DATASET:\n{context_snippet}\n\nGive a short answer. Include numbers if present."

        if use_openai and OPENAI_AVAILABLE and OPENAI_API_KEY and not httpx_is_incompatible(HTTPX_VERSION):
            try:
                client = OpenAI(api_key=OPENAI_API_KEY)
                resp = client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[{"role":"system","content":system},{"role":"user","content":user_prompt}],
                    temperature=0.2,
                )
                answer = resp.choices[0].message.content
            except Exception as e:
                answer = f"(OpenAI error) {e}"
        else:
            preview = "\n- ".join([c[:180] + "..." for c in contexts])
            answer = (
                "Local mode (no OpenAI): here are the most relevant snippets I would use:\n"
                f"- {preview}\n\nEnable 'Use OpenAI for answers' (top of this section) and ensure httpx==0.27.2."
            )

        st.markdown("### ✨ Answer")
        st.write(answer)

        with st.expander("📎 Context used (top retrieved chunks)"):
            for i, c in enumerate(contexts, 1):
                st.write(f"**[{i}]** {c[:1200]}{'...' if len(c)>1200 else ''}")
