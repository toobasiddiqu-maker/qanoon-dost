"""Qanoon Dost (قانون دوست) — Constitution of Pakistan + UDHR RAG assistant.

Knowledge base (verified at build time):
- Constitution of Pakistan: Government of Pakistan, Ministry of Law and Justice,
  2025 edition, as amended up to the Twenty-Seventh Amendment (Nov 2025).
  All Articles 1-280 plus 42 lettered articles (2A, 9A, 10A, 19A, 25A, ...) = 322 chunks.
- UDHR: all 30 articles + Preamble (Yale Avalon Project text of the 1948 Declaration).

The Groq API key is read ONLY from st.secrets["GROQ_API_KEY"] (set by the owner
in Streamlit Cloud Secrets). Without a key the app still runs and shows the
retrieved source articles.
"""
import base64
import json
import math
import os
import re
from collections import Counter

import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = "openai/gpt-oss-120b"
DISCLAIMER = "⚠️ یہ عام معلومات ہے، قانونی مشورہ (legal advice) نہیں۔ اپنے کیس کے لیے وکیل سے مشورہ کریں۔"

# ---------------------------------------------------------------- data
@st.cache_data
def load_chunks():
    chunks = []
    for fname in ("constitution.json", "udhr.json"):
        with open(os.path.join(BASE, "data", fname), encoding="utf-8") as f:
            chunks.extend(json.load(f))
    return chunks

# ------------------------------------------------- synonym / keyword map
# Roman Urdu + Urdu + English issue words -> English legal keywords in the texts
SYNONYMS = {
    "kiraya": "rent tenancy tenant landlord property", "کرایہ": "rent tenant landlord property",
    "rent": "rent tenant landlord property", "makan": "house residence property",
    "police": "arrest detention custody magistrate", "giraftari": "arrest detention custody",
    "گرفتاری": "arrest detention custody", "hirasat": "detention custody arrest",
    "naukri": "employment service work labour", "ملازمت": "employment service",
    "talaq": "marriage divorce family", "طلاق": "marriage divorce", "khula": "marriage divorce",
    "virasat": "property inheritance succession", "وراثت": "property inheritance",
    "taleem": "education free compulsory children", "تعلیم": "education free compulsory",
    "school": "education children", "bachay": "children education",
    "barabari": "equal equality discrimination citizens", "برابری": "equal equality discrimination",
    "aurat": "women sex discrimination equality", "عورت": "women sex equality",
    "mazhab": "religion religious freedom", "مذہب": "religion religious",
    "bolne": "speech expression freedom", "اظہار": "speech expression",
    "zindagi": "life liberty security person", "زندگی": "life liberty",
    "insaf": "fair trial due process justice court", "انصاف": "fair trial justice",
    "adalat": "court justice trial judge", "عدالت": "court justice",
    "vote": "vote election franchise", "ووٹ": "vote election",
    "jaidad": "property ownership", "جائیداد": "property",
    "mazdoor": "labour forced work slavery", "مزدور": "labour work",
    "bacha": "child children labour education", "بچہ": "child children",
    "shadi": "marriage family", "شادی": "marriage",
    "saza": "punishment penalty offence", "سزا": "punishment",
    "tashadud": "torture dignity cruel", "تشدد": "torture dignity",
    "ijazat": "freedom right", "haq": "right rights freedom", "حق": "right rights",
    "shehri": "citizen citizenship", "شہری": "citizen citizenship",
    "sarkari": "state government service", "tax": "tax taxation",
    "sehat": "health medical care", "صحت": "health",
    "mahol": "environment clean healthy", "ماحول": "environment",
    "maloomat": "information access", "معلومات": "information",
    "privacy": "privacy dignity home correspondence", "ghar": "home residence privacy",
    "safar": "movement residence travel", "passport": "movement citizenship nationality",
    "jalsa": "assembly association union", "union": "association union trade",
    "karobar": "trade business profession occupation", "کاروبار": "trade business",
    "barabar": "equal equality law citizens discrimination",
    "پولیس": "arrest detention custody magistrate", "گرفتار": "arrest detention custody",
    "کرایہ دار": "rent tenant property", "مالک": "owner property landlord",
    "بچوں": "children education free compulsory", "حقوق": "rights freedom",
    "شہریوں": "citizens equality rights", "قانون": "law rights",
}

STOP = set("the a an and or of to in is are shall be by for with as on at from any no not "
           "mera meri mujhe hai hain kya ka ki ke ko se mein ne aur bhi ye wo koi agar "
           "ہے ہیں کیا کا کی کے کو سے میں نے اور بھی یہ وہ کوئی اگر میرا میری مجھے".split())

def tokens(text):
    return [t for t in re.findall(r"[a-zA-Z]+|[\u0600-\u06FF]+", text.lower())
            if t not in STOP and len(t) > 2]

def expand(query):
    q = query.lower()
    extra = []
    for k, v in SYNONYMS.items():
        if k in q:
            extra.append(v)
    return tokens(query) + tokens(" ".join(extra))

@st.cache_data
def build_index():
    chunks = load_chunks()
    docs = [Counter(tokens(c["text"] + " " + c.get("title", ""))) for c in chunks]
    df = Counter()
    for d in docs:
        df.update(d.keys())
    avglen = sum(sum(d.values()) for d in docs) / max(len(docs), 1)
    return chunks, docs, df, avglen

def retrieve(query, top_k=6):
    """BM25-style scoring in pure Python."""
    chunks, docs, df, avglen = build_index()
    qterms = expand(query)
    if not qterms:
        return []
    n = len(docs)
    scores = []
    for i, d in enumerate(docs):
        dl = sum(d.values()) or 1
        s = 0.0
        for t in qterms:
            if t not in d:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            tf = d[t]
            s += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / avglen))
        if s > 0:
            # slight boost: fundamental-rights articles & UDHR for citizen problems
            art = chunks[i]["article"]
            if chunks[i]["doc"] == "udhr":
                s *= 1.15
            elif art.isdigit() and 7 <= int(art) <= 40:
                s *= 1.25
            scores.append((s, i))
    scores.sort(reverse=True)
    return [chunks[i] for _, i in scores[:top_k]]

def doc_label(c):
    if c["doc"] == "constitution":
        return f"آئینِ پاکستان — آرٹیکل {c['article']}"
    return f"UDHR — آرٹیکل {c['article']}"

# ---------------------------------------------------------------- Groq
def ask_groq(question, sources):
    import requests
    key = st.secrets.get("GROQ_API_KEY", "")
    if not key:
        return None
    context = "\n\n".join(
        f"[{ 'Constitution of Pakistan' if c['doc']=='constitution' else 'UDHR'} "
        f"Article {c['article']}]\n{c['text'][:2500]}" for c in sources)
    system = (
        "You are 'Qanoon Dost', a legal-information assistant for ordinary people in Pakistan. "
        "Answer ONLY from the articles provided below. Rules: (1) Never invent law, articles, "
        "sections, punishments or procedures that are not in the provided text. (2) Cite the "
        "article number(s) you used, e.g. 'آئینِ پاکستان آرٹیکل 10' or 'UDHR آرٹیکل 9'. "
        "(3) Explain in easy Urdu (Urdu script), short and clear, like explaining to a layperson. "
        "(4) If the provided articles do not answer the question, say clearly in Urdu: "
        "'یہ بات فراہم کردہ آئین/UDHR کے متن میں نہیں ہے' and do not guess. "
        "(5) This is general information, not legal advice; do not tell the user what to do in "
        "their specific case. (6) If the question is about a provincial/ordinary law (rent act, "
        "family law procedure, PPC etc.) that is not in the Constitution/UDHR text, say so plainly. "
        "(7) FORMAT — always give the answer in TWO sections with exactly these headings: "
        "first '## آسان اردو میں جواب' followed by the easy-Urdu explanation citing the article "
        "number(s); then '## Answer in English' followed by the same answer in proper, "
        "professional English citing the SAME article number(s). Both sections must be grounded "
        "only in the provided articles; if the answer is not in the provided text, the Urdu "
        "section must say 'یہ بات فراہم کردہ آئین/UDHR کے متن میں نہیں ہے' and the English "
        "section must say 'This matter is not covered in the provided text of the Constitution/UDHR.'"
    )
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": MODEL, "temperature": 0.2,
              "messages": [{"role": "system", "content": system},
                           {"role": "user", "content":
                            f"Articles:\n{context}\n\nUser question: {question}"}]},
        timeout=90)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

# ---------------------------------------------------------------- UI
st.set_page_config(page_title="قانون دوست | Qanoon Dost", page_icon="⚖️", layout="centered")

@st.cache_data
def asset_b64(name):
    with open(os.path.join(BASE, "assets", name), "rb") as f:
        return base64.b64encode(f.read()).decode()

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600;700&display=swap');
@font-face { font-family:'Jameel Noori Nastaleeq';
  src:url('app/static/JameelNooriNastaleeq.woff2') format('woff2'),
      url('https://cdn.jsdelivr.net/npm/jameel-noori/fonts/jameel-noori-nastaleeq4.woff2') format('woff2');
  font-display:swap; }
:root{ --cream:#f7f0dd; --brown:#3b2416; --maroon:#6d1220; --black:#171310; --gold:#c9a227; }
.stApp{ background:linear-gradient(180deg,#fbf6e7 0%,var(--cream) 55%,#efe3c8 100%); }
html,body,[class*="css"]{ font-family:'Jameel Noori Nastaleeq','Noto Nastaliq Urdu',serif !important; }
.urdu{ direction:rtl; text-align:right; line-height:2.6; color:var(--black); padding:6px 2px; }
.law-img{ width:100%; display:block; border:3px solid var(--gold); border-radius:18px;
  box-shadow:0 10px 30px rgba(59,36,22,.35); }
.hero{ direction:rtl; text-align:center; background:linear-gradient(160deg,#241407,#3b2416 55%,#6d1220);
  border:3px solid var(--gold); border-radius:18px; padding:18px 18px 26px; margin:14px 0;
  box-shadow:0 10px 30px rgba(59,36,22,.35); }
.hero h1{ color:#f7f0dd; font-size:58px; margin:0; line-height:2.1; padding:10px 0 0;
  font-family:'Jameel Noori Nastaleeq','Noto Nastaliq Urdu',serif; font-weight:400; }
.hero .sub{ color:#e8d9ae; font-size:22px; line-height:2.6; padding:4px 6px 8px;
  font-family:'Jameel Noori Nastaleeq','Noto Nastaliq Urdu',serif; }
.hero .rule{ width:180px; height:3px; background:var(--gold); margin:2px auto 6px; border-radius:2px; }
.card{ direction:rtl; text-align:right; background:#fffaf0; border:1px solid #d9c48f;
  border-right:6px solid var(--maroon); border-radius:12px; padding:18px 20px 22px; margin:10px 0;
  line-height:2.6; font-size:20px; }
.answer-head{ direction:rtl; text-align:right; color:var(--maroon); font-size:26px;
  line-height:2.4; padding:8px 2px 0; }
.answer-en{ direction:ltr; text-align:left; background:#fffaf0; border:1px solid #d9c48f;
  border-left:6px solid var(--brown); border-radius:12px; padding:16px 20px; margin:10px 0;
  font-family:Georgia,'Times New Roman',serif !important; font-size:17px; line-height:1.75;
  color:var(--black); }
.answer-en-head{ direction:ltr; text-align:left; color:var(--brown); font-size:22px;
  font-family:Georgia,'Times New Roman',serif !important; font-weight:700;
  letter-spacing:.4px; padding:14px 2px 0; }
.disclaimer{ direction:rtl; text-align:center; background:#6d1220; color:#fff7e0;
  border-radius:10px; padding:12px 16px 16px; line-height:2.5; font-size:19px; margin:10px 0; }
.source{ direction:ltr; text-align:left; font-family:Georgia,serif !important; font-size:15px;
  line-height:1.65; background:#fff; border:1px solid #d9c48f; border-radius:10px;
  padding:12px 16px; margin:8px 0; }
.stTextArea textarea{ direction:rtl; text-align:right; font-size:21px; line-height:2.5;
  padding:14px 16px;
  font-family:'Jameel Noori Nastaleeq','Noto Nastaliq Urdu',serif !important; }
.stTextArea label p, .stExpander summary p{ line-height:2.4; font-size:19px; }
.stButton>button{ background:var(--maroon); color:#fff7e0; border:2px solid var(--gold);
  border-radius:10px; font-size:19px; padding:10px 18px 14px; line-height:2.4; height:auto;
  white-space:normal; }
.stButton>button:hover{ background:#85182a; color:#fff; }
.footer-note{ direction:rtl; text-align:center; font-size:17px; color:#3b2416;
  line-height:2.6; padding:10px 6px 4px; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    f'<img class="law-img" src="data:image/webp;base64,{asset_b64("header-law.webp")}" '
    'alt="ترازوئے انصاف، قانون کی کتابیں اور عدالت کے ستون">',
    unsafe_allow_html=True)

st.markdown("""
<div class="hero">
 <h1>قانون دوست</h1>
 <div class="rule"></div>
 <div class="sub">آئینِ پاکستان اور انسانی حقوق کے عالمی اعلامیے (UDHR) کی روشنی میں<br>
 اپنے مسئلے سے متعلق آرٹیکل آسان اردو اور انگریزی میں جانیں</div>
</div>""", unsafe_allow_html=True)

st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)

st.markdown("""
<div class="card"><b>اس ایپ میں کیا ہے؟</b><br>
• <b>آئینِ پاکستان</b> — حکومتِ پاکستان، وزارتِ قانون و انصاف کا 2025ء ایڈیشن،
<b>ستائیسویں ترمیم (نومبر 2025ء)</b> تک کی تمام ترامیم شامل۔ آرٹیکل 1 تا 280 اور
حرفی آرٹیکلز (2A، 9A، 10A، 19A، 25A وغیرہ) سمیت کل <b>322 آرٹیکلز</b>۔<br>
• <b>UDHR</b> — انسانی حقوق کا عالمی اعلامیہ 1948ء، تمام <b>30 آرٹیکلز</b> + تمہید۔<br>
صوبائی قوانین (کرایہ ایکٹ، فیملی قوانین، تعزیراتِ پاکستان وغیرہ) اس میں شامل نہیں ہیں۔
جواب صرف انہی دو دستاویزات سے دیا جاتا ہے اور ماخذ آرٹیکل نیچے دکھایا جاتا ہے تاکہ تصدیق ہو سکے۔</div>
""", unsafe_allow_html=True)

EXAMPLES = [
    "پولیس نے میرے بھائی کو گرفتار کر لیا ہے، ہمارے حقوق کیا ہیں؟",
    "کیا بچوں کی تعلیم مفت اور لازمی ہے؟",
    "کیا قانون کے سامنے سب شہری برابر ہیں؟",
    "مالک مکان کرایہ بڑھا رہا ہے، آئین کیا کہتا ہے؟",
    "کیا مجھے منصفانہ مقدمے (fair trial) کا حق ہے؟",
]
st.markdown('<div class="urdu" style="font-size:20px"><b>مثال کے سوالات:</b></div>',
            unsafe_allow_html=True)
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex, key=ex):
        st.session_state["q"] = ex

question = st.text_area("اپنا مسئلہ یا سوال یہاں لکھیں (اردو، رومن اردو یا انگریزی):",
                        key="q", height=110,
                        placeholder="مثلاً: police ne giraftar kar liya, mere haqooq kya hain?")

if st.button("جواب دیکھیں ⚖️"):
    if not question.strip():
        st.warning("پہلے اپنا سوال لکھیں۔")
    else:
        sources = retrieve(question)
        if not sources:
            st.markdown('<div class="card">معذرت، آپ کے سوال سے متعلق کوئی آرٹیکل نہیں ملا۔ '
                        'سوال ذرا تفصیل سے لکھ کر دوبارہ کوشش کریں۔</div>', unsafe_allow_html=True)
        else:
            answer = None
            try:
                with st.spinner("آرٹیکلز دیکھ کر جواب تیار ہو رہا ہے…"):
                    answer = ask_groq(question, sources)
            except Exception:
                answer = None
            if answer:
                ur_part, en_part = answer, ""
                if "## Answer in English" in answer:
                    ur_part, en_part = answer.split("## Answer in English", 1)
                ur_part = ur_part.replace("## آسان اردو میں جواب", "").strip()
                en_part = en_part.strip()
                st.markdown('<div class="answer-head"><b>آسان اردو میں جواب</b></div>',
                            unsafe_allow_html=True)
                st.markdown(f'<div class="card">{ur_part}</div>', unsafe_allow_html=True)
                if en_part:
                    st.markdown('<div class="answer-en-head">Answer in English</div>',
                                unsafe_allow_html=True)
                    st.markdown(f'<div class="answer-en">{en_part}</div>',
                                unsafe_allow_html=True)
            else:
                st.markdown('<div class="card">ابھی AI جواب کی سہولت فعال نہیں ہے '
                            '(API key شامل نہیں کی گئی)۔ نیچے آپ کے سوال سے متعلق اصل آرٹیکلز '
                            'دیے گئے ہیں، انہیں پڑھ کر آپ خود بھی رہنمائی لے سکتے ہیں۔</div>',
                            unsafe_allow_html=True)
            st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
            with st.expander("📜 ماخذ آرٹیکلز (تصدیق کے لیے اصل متن)"):
                for c in sources:
                    st.markdown(f"**{doc_label(c)}**")
                    st.markdown(f'<div class="source">{c["text"]}</div>', unsafe_allow_html=True)

st.markdown(
    f'<img class="law-img" src="data:image/webp;base64,{asset_b64("footer-court.webp")}" '
    'alt="عدالت کی عمارت اور ستون">',
    unsafe_allow_html=True)

st.markdown("""
<div class="footer-note">
قانون دوست — عام معلومات کے لیے۔ ماخذ: آئینِ پاکستان (وزارتِ قانون و انصاف، 2025ء، ستائیسویں ترمیم تک)
اور UDHR 1948ء۔</div>""", unsafe_allow_html=True)
