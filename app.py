"""Qanoon Dost (قانون دوست) — Constitution of Pakistan + UDHR + Sindh laws RAG assistant.

Knowledge base (verified at build time):
- Constitution of Pakistan: Government of Pakistan, Ministry of Law and Justice,
  2025 edition, as amended up to the Twenty-Seventh Amendment (Nov 2025).
  All Articles 1-280 plus 42 lettered articles (2A, 9A, 10A, 19A, 25A, ...) = 322 chunks.
- UDHR: all 30 articles + Preamble (Yale Avalon Project text of the 1948 Declaration).
- Sindh laws (data/sindh_laws.json, 178 section chunks, official texts — Sindh Judicial
  Academy / Sindh Code, sindhlaws.gov.pk): Sind Rented Premises Ordinance, 1979 (ss.1-27
  incl. 15-A, 21-A); Sindh Consumer Protection Act, 2014 (ss.1-40, amended to 2023);
  Sindh Payment of Wages Act, 2015 (ss.1-29); Sindh Minimum Wages Act, 2015 (ss.1-21,
  as enacted 2016 — 2018 amendment to s.3 not incorporated, noted in data);
  Sindh Child Marriages Restraint Act, 2013 (ss.1-13); Muslim Family Laws Ordinance,
  1961 (ss.1-13, amended to 4 Dec 2021, applicable in Sindh); West Pakistan Family
  Courts Act, 1964 (ss.1-26 incl. lettered sections + Schedule, applicable in Sindh).
  Other provinces' laws are NOT included yet.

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
    for fname in ("constitution.json", "udhr.json", "sindh_laws.json"):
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
    # --- Sindh laws ---
    "karachi": "sindh rent tenant landlord premises consumer wages",
    "sindh": "sindh rent consumer wages family",
    "kirayadar": "tenant rent landlord premises eviction controller",
    "کرایہ دار": "tenant rent landlord premises eviction",
    "malik makan": "landlord rent tenant eviction premises",
    "eviction": "evict tenant landlord controller premises possession",
    "bedakhli": "evict tenant possession landlord controller",
    "بے دخلی": "evict tenant possession landlord",
    "fair rent": "fair rent controller landlord tenant increase",
    "nafaqa": "maintenance wife husband family court",
    "نفقہ": "maintenance wife husband",
    "khula": "khula dissolution marriage maintenance dower family court",
    "خلع": "khula dissolution marriage maintenance",
    "haq mehr": "dower marriage wife", "حق مہر": "dower marriage",
    "tankhwah": "wages payment employer worker salary deductions",
    "تنخواہ": "wages payment employer worker",
    "salary": "wages payment employer deductions delay",
    "mazdoori": "wages worker minimum employer payment",
    "کم از کم اجرت": "minimum wages worker employer",
    "consumer": "consumer defective product service complaint court refund",
    "dhoka": "false deceptive misleading representation consumer fraud",
    "دھوکا": "false deceptive misleading consumer",
    "refund": "refund return consumer product defective receipt",
    "receipt": "receipt purchaser consumer price",
    "kam umri": "child marriage eighteen punishment solemnizing",
    "کم عمری": "child marriage eighteen punishment",
    "bachi ki shadi": "child marriage eighteen punishment parent guardian",
    "nikah": "marriage registration nikah talaq dower",
    "dusri shadi": "polygamy marriage permission arbitration council",
    "custody": "custody children guardianship visitation family court",
    "bachon ki hawalgi": "custody children visitation guardianship",
    # --- ordinary words (no legal keyword) ---
    "pakar": "arrest detention custody grounds informed legal practitioner magistrate",
    "pakra": "arrest detention custody grounds informed legal practitioner magistrate",
    "band kar diya": "arrest detention custody grounds informed magistrate",
    "band kar": "detention custody arrest",
    "qaid": "detention custody arrest imprisonment",
    "قید": "detention custody arrest", "پکڑ": "arrest detention custody",
    "بند کر دیا": "detention custody arrest grounds",
    "wajah nahi batayi": "grounds arrest informed detention",
    "wakeel se": "legal practitioner counsel defence arrest",
    "kharcha": "maintenance wife children husband family court",
    "خرچہ": "maintenance wife children",
    "bachon ka kharcha": "maintenance children wife husband family court",
    "alag rehna": "maintenance wife husband dissolution marriage family",
    "biwi": "wife marriage maintenance dower family",
    "بیوی": "wife marriage maintenance",
    "kharab cheez": "defective product consumer goods refund receipt",
    "خراب چیز": "defective product consumer refund",
    "paisay wapas": "refund return defective product consumer receipt",
    "پیسے واپس": "refund defective product consumer",
    "raseed": "receipt purchaser consumer price defective",
    "رسید": "receipt consumer purchaser",
    "dukaan": "consumer seller trader defective product",
    "دکان": "consumer seller defective product",
    "bechi": "sale seller consumer defective product",
    "boss": "employer wages payment worker salary",
    "paisay nahi diye": "wages payment employer worker unpaid salary deductions delay claims",
    "پیسے نہیں دیے": "wages payment employer unpaid",
    "kaam ke paisay": "wages payment worker employer salary",
    "tankhwah nahi": "wages payment employer unpaid delay",
    "nikal raha": "evict tenant landlord possession premises controller",
    "ghar se nikal": "evict tenant landlord possession premises",
    "ghar khali": "evict tenant possession landlord premises",
    "school fees": "education free compulsory children",
    "fees ke paisay": "education free compulsory children",
    "bolne se roka": "speech expression freedom press",
    "baat kehne": "speech expression freedom",
    "azadi": "freedom liberty rights speech",
    "آزادی": "freedom liberty rights",
    "roka ja raha": "freedom restriction rights",
    "mara": "torture dignity cruelty assault",
    "maar": "torture dignity cruelty",
    "zabardasti": "forced labour slavery coercion",
    "kaam karwa": "forced labour work wages employer",
    "bache ko kaam": "child labour children work education",
    "chhoti umar": "child marriage eighteen",
    "umr kam": "child marriage eighteen",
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
    docs = [Counter(tokens(c["text"] + " " + c.get("title", "") + " " + c.get("act", ""))) for c in chunks]
    df = Counter()
    for d in docs:
        df.update(d.keys())
    avglen = sum(sum(d.values()) for d in docs) / max(len(docs), 1)
    return chunks, docs, df, avglen

def rewrite_query(question):
    """Light upgrade: rewrite an ordinary-word question into English legal
    search keywords via Groq, for SEARCH ONLY (never shown as law).
    Returns '' if no key / any failure, so retrieval falls back silently."""
    try:
        import requests
        key = st.secrets.get("GROQ_API_KEY", "")
        if not key:
            return ""
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": MODEL, "temperature": 0, "max_tokens": 120,
                  "messages": [
                      {"role": "system", "content":
                       "You convert a layperson's problem (Urdu, Roman Urdu or English) "
                       "into concise English legal SEARCH KEYWORDS for searching the "
                       "Constitution of Pakistan, the UDHR, and these Sindh laws: Sind "
                       "Rented Premises Ordinance 1979, Sindh Consumer Protection Act "
                       "2014, Sindh Payment of Wages Act 2015, Sindh Minimum Wages Act "
                       "2015, Sindh Child Marriages Restraint Act 2013, Muslim Family "
                       "Laws Ordinance 1961, West Pakistan Family Courts Act 1964. "
                       "Output ONLY 6-14 keywords/concepts and the likely act or article "
                       "topic, e.g. 'arrest detention grounds informed legal practitioner "
                       "magistrate Article 10'. No sentences, no answer, no explanation. "
                       "If the topic is clearly NOT covered by those texts (e.g. driving "
                       "licence fees, passport fees, traffic fines), output exactly: NONE"},
                      {"role": "user", "content": question}]},
            timeout=15)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"].strip()
        if not text or text.upper().startswith("NONE"):
            return ""
        return text[:300]
    except Exception:
        return ""

def retrieve(query, top_k=6, extra_keywords=""):
    """BM25-style scoring in pure Python. extra_keywords = rewritten legal
    keywords (search only). Relevance gate: a chunk must match >=2 distinct
    query terms, or 1 rare term (in <=3 chunks, e.g. 'khula'), so a single
    generic word ('fees') cannot pull in unrelated law."""
    chunks, docs, df, avglen = build_index()
    qterms = expand(query) + tokens(extra_keywords)
    if not qterms:
        return []
    n = len(docs)
    scores = []
    for i, d in enumerate(docs):
        dl = sum(d.values()) or 1
        s = 0.0
        matched = set()
        for t in qterms:
            if t not in d:
                continue
            matched.add(t)
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            tf = d[t]
            s += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / avglen))
        if s > 0 and (len(matched) >= 2 or
                      any(df[t] <= 3 for t in matched)):
            # slight boost: fundamental-rights articles & UDHR for citizen problems
            art = chunks[i]["article"]
            if chunks[i]["doc"] == "sindh":
                s *= 1.3
            elif chunks[i]["doc"] == "udhr":
                s *= 1.15
            elif art.isdigit() and 7 <= int(art) <= 40:
                s *= 1.25
            scores.append((s, i))
    scores.sort(reverse=True)
    return [chunks[i] for _, i in scores[:top_k]]

def doc_label(c):
    if c["doc"] == "constitution":
        return f"آئینِ پاکستان — آرٹیکل {c['article']}"
    if c["doc"] == "sindh":
        return f"{c['act']} — دفعہ {c['section']}" + (f" ({c['title']})" if c.get("title") else "")
    return f"UDHR — آرٹیکل {c['article']}"

def clean_urdu_answer(text):
    """Safety net for RTL rendering: inverted commas appear mirrored in Urdu
    text, and nested citation parentheses garble. Convert quote marks to
    correctly paired Urdu guillemets (opening », closing « in logical order),
    drop single quotes, and flatten nested clause citations. Urdu section
    only — the English section is never passed through here."""
    out, quote_positions, opening = [], [], True
    for ch in text:
        if ch in "“”\"«»":
            quote_positions.append(len(out))
            out.append("»" if opening else "«")
            opening = not opening
        elif ch in "‘’'":
            continue  # single quotes/apostrophes: strip
        else:
            out.append(ch)
    if not opening and quote_positions:
        out[quote_positions[-1]] = ""  # unpaired quote: remove it
    text = "".join(out)
    # آرٹیکل 10((1)) and آرٹیکل 10(1) -> آرٹیکل 10، شق 1 (no nested parentheses;
    # an outer citation parenthesis, as in (…آرٹیکل 10(2))۔, is preserved)
    text = re.sub(r"(آرٹیکل|دفعہ)\s*(\d+)\s*\(\s*\(\s*(\d+)\s*\)\s*\)",
                  r"\1 \2، شق \3", text)
    text = re.sub(r"(آرٹیکل|دفعہ)\s*(\d+)\s*\(\s*(\d+)\s*\)", r"\1 \2، شق \3", text)
    # Quotes hugging a parenthesised citation are redundant: (»…«) -> (…)
    text = text.replace("(»", "(").replace("«)", ")")
    # ((1)) -> (شق 1)
    text = re.sub(r"\(\s*\(\s*(\d+)\s*\)\s*\)", r"(شق \1)", text)
    # Mirrored citation parentheses: )آئینِ پاکستان آرٹیکل 10( -> (آئینِ پاکستان آرٹیکل 10)
    text = re.sub(r"\)\s*([^()\n]{0,60}?(?:آرٹیکل|دفعہ|UDHR)[^()\n]{0,40}?)\s*\(",
                  r"(\1)", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"»\s+", "»", text)
    text = re.sub(r"\s+«", "«", text)
    return text

# ---------------------------------------------------------------- Groq
def ask_groq(question, sources):
    import requests
    key = st.secrets.get("GROQ_API_KEY", "")
    if not key:
        return None
    def ctx_label(c):
        if c["doc"] == "sindh":
            return f"{c['act']}, Section {c['section']}"
        return (f"{'Constitution of Pakistan' if c['doc']=='constitution' else 'UDHR'} "
                f"Article {c['article']}")
    context = "\n\n".join(f"[{ctx_label(c)}]\n{c['text'][:2500]}" for c in sources)
    system = (
        "You are 'Qanoon Dost', a legal-information assistant for ordinary people in Pakistan. "
        "Answer ONLY from the legal texts provided below (Constitution of Pakistan, UDHR, and "
        "Sindh provincial laws). Rules: (1) Never invent law, articles, sections, punishments "
        "or procedures that are not in the provided text. (2) Cite the exact source you used: "
        "for the Constitution/UDHR the article number, e.g. 'آئینِ پاکستان آرٹیکل 10' or "
        "'UDHR آرٹیکل 9'; for Sindh laws the act name and section number, e.g. "
        "'Sind Rented Premises Ordinance, 1979, Section 15'. "
        "(3) Explain in easy Urdu (Urdu script), short and clear, like explaining to a layperson. "
        "(4) If the provided texts do not answer the question, say clearly in Urdu: "
        "'یہ بات فراہم کردہ قانونی متن میں نہیں ہے' and do not guess. "
        "(5) This is general information, not legal advice; do not tell the user what to do in "
        "their specific case. (6) Sindh laws included are only: Sind Rented Premises Ordinance "
        "1979, Sindh Consumer Protection Act 2014, Sindh Payment of Wages Act 2015, Sindh "
        "Minimum Wages Act 2015, Sindh Child Marriages Restraint Act 2013, Muslim Family Laws "
        "Ordinance 1961 and West Pakistan Family Courts Act 1964 (both applicable in Sindh). "
        "If the question is about another province's law or a law not in the provided text "
        "(e.g. PPC), say so plainly. "
        "(7) FORMAT — always give the answer in TWO sections with exactly these headings: "
        "first '## آسان اردو میں جواب' followed by the easy-Urdu explanation citing the "
        "article/section number(s); then '## Answer in English' followed by the same answer "
        "in proper, professional English citing the SAME article/section number(s). Both "
        "sections must be grounded only in the provided texts; if the answer is not in the "
        "provided text, the Urdu section must say 'یہ بات فراہم کردہ قانونی متن میں نہیں ہے' "
        "and the English section must say 'This matter is not covered in the provided legal texts.' "
        "(8) QUOTATION MARKS — in the URDU section do NOT use inverted commas or quotation "
        "marks of any kind (no “ ”, no \" \", no ‘ ’): they render reversed in right-to-left "
        "Urdu text. Cite plainly in parentheses without quotes, e.g. "
        "(آئینِ پاکستان، آرٹیکل 10، شق 1) — write the clause as 'شق 1', never nested "
        "parentheses like 10(1) inside another parenthesis. Paraphrase any quoted phrase of "
        "the law in your own easy words instead of quoting it; only if a quote is truly "
        "unavoidable, use Urdu guillemets »…«. The English section may use normal quotation "
        "marks and citations like Article 10(1)."
    )
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": MODEL, "temperature": 0.2,
              "messages": [{"role": "system", "content": system},
                           {"role": "user", "content":
                            f"Legal texts:\n{context}\n\nUser question: {question}"}]},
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
/* Same file mapped to normal AND bold, so bold Urdu never falls back to another font */
@font-face { font-family:'Jameel Noori Nastaleeq'; font-weight:400; font-style:normal;
  src:url('app/static/JameelNooriNastaleeq.woff2') format('woff2'),
      url('https://cdn.jsdelivr.net/npm/jameel-noori/fonts/jameel-noori-nastaleeq4.woff2') format('woff2');
  font-display:swap; }
@font-face { font-family:'Jameel Noori Nastaleeq'; font-weight:700; font-style:normal;
  src:url('app/static/JameelNooriNastaleeq.woff2') format('woff2'),
      url('https://cdn.jsdelivr.net/npm/jameel-noori/fonts/jameel-noori-nastaleeq4.woff2') format('woff2');
  font-display:swap; }
:root{ --cream:#f7f0dd; --brown:#3b2416; --maroon:#6d1220; --black:#171310; --gold:#c9a227;
  --urdu-font:'Jameel Noori Nastaleeq','Noto Nastaliq Urdu',serif; }
.stApp{ background:linear-gradient(180deg,#fbf6e7 0%,var(--cream) 55%,#efe3c8 100%); }
/* Streamlit sets its own font on emotion-cache classes inside markdown, buttons,
   textarea, labels and expanders — that out-specified the old [class*="css"] rule,
   so only our custom hero classes showed Jameel Noori. Force it everywhere Urdu
   can appear; English blocks are re-asserted in Georgia further below. */
html, body, .stApp, .stApp *,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] *,
[data-testid="stText"], [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *,
[data-testid="stAlert"], [data-testid="stAlert"] *,
[data-testid="stSpinner"], [data-testid="stSpinner"] *,
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown strong, .stMarkdown em,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
.stButton, .stButton button, .stButton button p, .stButton button div, .stButton button span,
.stTextArea, .stTextArea textarea, .stTextArea textarea::placeholder, .stTextArea label,
.stTextArea label p, .stExpander summary, .stExpander summary p, .stExpander summary span,
label, label p, button, button p, textarea, input {
  font-family:var(--urdu-font) !important; }
.urdu{ direction:rtl; text-align:right; line-height:2.6; color:var(--black); padding:6px 2px;
  font-family:var(--urdu-font) !important; }
.section-head{ direction:rtl; text-align:right; color:var(--maroon); font-size:26px;
  line-height:2.4; padding:14px 2px 2px; font-family:var(--urdu-font) !important; }
.section-head .gold-rule{ display:block; width:110px; height:3px; background:var(--gold);
  border-radius:2px; margin:0 0 4px auto; }
.law-img{ width:100%; display:block; border:3px solid var(--gold); border-radius:18px;
  box-shadow:0 10px 30px rgba(59,36,22,.35); }
.hero{ direction:rtl; text-align:center; background:linear-gradient(160deg,#241407,#3b2416 55%,#6d1220);
  border:3px solid var(--gold); border-radius:18px; padding:18px 18px 26px; margin:14px 0;
  box-shadow:0 10px 30px rgba(59,36,22,.35); }
.hero h1{ color:#f7f0dd; font-size:58px; margin:0; line-height:2.1; padding:10px 0 0;
  font-family:var(--urdu-font) !important; font-weight:400; }
.hero .sub{ color:#e8d9ae; font-size:22px; line-height:2.6; padding:4px 6px 8px;
  font-family:var(--urdu-font) !important; }
.hero .rule{ width:180px; height:3px; background:var(--gold); margin:2px auto 6px; border-radius:2px; }
.card{ direction:rtl; text-align:right; background:linear-gradient(180deg,#fffdf6,#fffaf0);
  border:1px solid #d9c48f; border-right:6px solid var(--maroon); border-radius:14px;
  padding:18px 20px 22px; margin:10px 0; line-height:2.6; font-size:20px;
  font-family:var(--urdu-font) !important; box-shadow:0 4px 16px rgba(59,36,22,.12); }
.card, .card *, .disclaimer, .disclaimer *, .footer-note, .footer-note *,
.answer-head, .answer-head *{ font-family:var(--urdu-font) !important; }
.card .card-title{ color:var(--maroon); font-size:26px; line-height:2.4; }
.card .card-sub{ color:var(--brown); font-size:21px; line-height:2.5; margin-top:8px; }
.card .gold-rule{ display:block; width:110px; height:3px; background:var(--gold);
  border-radius:2px; margin:2px 0 8px auto; }
.feature-row{ direction:rtl; display:flex; gap:10px; margin:12px 0 4px; }
.feature{ flex:1 1 0; text-align:center; background:linear-gradient(165deg,#2a1608,#3b2416 60%,#6d1220);
  border:2px solid var(--gold); border-radius:14px; padding:12px 6px 16px;
  box-shadow:0 6px 18px rgba(59,36,22,.28); }
.feature .num{ color:var(--gold); font-size:34px; line-height:1.5;
  font-family:Georgia,'Times New Roman',serif !important; font-weight:700; }
.feature .lbl{ color:#f7f0dd; font-size:19px; line-height:2.4; padding:2px 2px 0;
  font-family:var(--urdu-font) !important; }
.answer-head{ direction:rtl; text-align:right; color:var(--maroon); font-size:26px;
  line-height:2.4; padding:8px 2px 0; }
.answer-en{ direction:ltr; text-align:left; background:#fffaf0; border:1px solid #d9c48f;
  border-left:6px solid var(--brown); border-radius:12px; padding:16px 20px; margin:10px 0;
  font-family:Georgia,'Times New Roman',serif !important; font-size:17px; line-height:1.75;
  color:var(--black); }
.answer-en-head{ direction:ltr; text-align:left; color:var(--brown); font-size:22px;
  font-family:Georgia,'Times New Roman',serif !important; font-weight:700;
  letter-spacing:.4px; padding:14px 2px 0; }
/* English blocks stay Georgia LTR (re-asserted after the global Urdu rule) */
.answer-en, .answer-en *, .answer-en-head, .source, .source *{
  font-family:Georgia,'Times New Roman',serif !important; }
.disclaimer{ direction:rtl; text-align:center;
  background:linear-gradient(160deg,#57101c,#6d1220); color:#fff7e0;
  border:1px solid var(--gold); border-radius:12px; padding:12px 16px 16px;
  line-height:2.5; font-size:19px; margin:10px 0;
  box-shadow:0 4px 14px rgba(109,18,32,.3); }
.source{ direction:ltr; text-align:left; font-size:15px;
  line-height:1.65; background:#fff; border:1px solid #d9c48f; border-radius:10px;
  padding:12px 16px; margin:8px 0; }
.stTextArea textarea{ direction:rtl; text-align:right; font-size:21px; line-height:2.5;
  padding:16px; background:#fffdf6; border:2px solid #d9c48f; border-radius:14px;
  font-family:var(--urdu-font) !important; }
.stTextArea textarea:focus{ border-color:var(--gold);
  box-shadow:0 0 0 2px rgba(201,162,39,.35); }
.stTextArea textarea::placeholder{ font-family:var(--urdu-font) !important;
  line-height:2.5; color:#8a7a5c; }
.stTextArea label p, .stExpander summary p{ line-height:2.4; font-size:19px;
  font-family:var(--urdu-font) !important; }
[data-testid="stExpander"]{ background:#fffaf0; border:1px solid #d9c48f;
  border-radius:12px; }
[data-testid="stAlert"]{ direction:rtl; text-align:right; line-height:2.5; }
/* Example chips + submit: full text, wraps, auto height — never truncated */
.stButton>button{ background:linear-gradient(160deg,#57101c,#6d1220); color:#fff7e0;
  border:2px solid var(--gold); border-radius:12px; font-size:19px;
  padding:8px 16px 14px; line-height:2.4; height:auto; min-height:0;
  white-space:normal; overflow:visible; text-overflow:clip; word-break:break-word;
  font-family:var(--urdu-font) !important; }
.stButton>button p, .stButton>button div, .stButton>button span{
  white-space:normal !important; overflow:visible !important; text-overflow:clip !important;
  line-height:2.4 !important; font-family:var(--urdu-font) !important; }
.stButton>button:hover{ background:#85182a; color:#fff; border-color:var(--gold); }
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
 <div class="sub">آئینِ پاکستان، انسانی حقوق کے عالمی اعلامیے (UDHR) اور سندھ کے عام قوانین کی روشنی میں<br>
 اپنے مسئلے سے متعلق آرٹیکل/دفعہ آسان اردو اور انگریزی میں جانیں</div>
</div>""", unsafe_allow_html=True)

st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)

st.markdown("""
<div class="feature-row">
 <div class="feature"><div class="num">322</div><div class="lbl">آئینِ پاکستان<br>آرٹیکلز</div></div>
 <div class="feature"><div class="num">30</div><div class="lbl">UDHR<br>آرٹیکلز</div></div>
 <div class="feature"><div class="num">7</div><div class="lbl">سندھ قوانین<br>ایکٹس</div></div>
</div>""", unsafe_allow_html=True)

st.markdown("""
<div class="card"><span class="card-title"><b>اس ایپ میں کیا ہے؟</b></span>
<span class="gold-rule"></span>
<span class="card-sub"><b>آئینِ پاکستان</b></span><br>
حکومتِ پاکستان، وزارتِ قانون و انصاف کا 2025ء ایڈیشن،
<b>ستائیسویں ترمیم (نومبر 2025ء)</b> تک کی تمام ترامیم شامل۔ آرٹیکل 1 تا 280 اور
حرفی آرٹیکلز (2A، 9A، 10A، 19A، 25A وغیرہ) سمیت کل <b>322 آرٹیکلز</b>۔<br>
<span class="card-sub"><b>انسانی حقوق کا عالمی اعلامیہ (UDHR)</b></span><br>
1948ء کا اعلامیہ، تمام <b>30 آرٹیکلز</b> + تمہید۔<br>
<span class="card-sub"><b>سندھ کے عام قوانین</b></span><br>
Sind Rented Premises Ordinance, 1979 (کرایہ)؛
Sindh Consumer Protection Act, 2014 (صارف)؛ Sindh Payment of Wages Act, 2015 اور
Sindh Minimum Wages Act, 2015 (مزدوری/تنخواہ)؛ Sindh Child Marriages Restraint Act, 2013
(کم عمری کی شادی)؛ Muslim Family Laws Ordinance, 1961 اور West Pakistan Family Courts Act, 1964
(طلاق/خلع/نفقہ — یہ دونوں سندھ میں لاگو ہیں)۔<br>
دیگر صوبوں کے قوانین اور تعزیراتِ پاکستان (PPC) وغیرہ ابھی اس میں شامل نہیں ہیں۔
جواب صرف انہی دستاویزات سے دیا جاتا ہے اور ماخذ آرٹیکل/دفعہ نیچے دکھایا جاتا ہے تاکہ تصدیق ہو سکے۔</div>
""", unsafe_allow_html=True)

EXAMPLES = [
    "پولیس نے میرے بھائی کو گرفتار کر لیا ہے، ہمارے حقوق کیا ہیں؟",
    "کیا بچوں کی تعلیم مفت اور لازمی ہے؟",
    "کیا قانون کے سامنے سب شہری برابر ہیں؟",
    "کراچی میں مالک مکان کرایہ بڑھا کر گھر خالی کرنے کو کہہ رہا ہے، سندھ کا قانون کیا کہتا ہے؟",
    "کیا مجھے منصفانہ مقدمے (fair trial) کا حق ہے؟",
]
st.markdown('<div class="section-head"><b>مثال کے سوالات</b>'
            '<span class="gold-rule"></span></div>', unsafe_allow_html=True)
# Full-width chips: on a phone, 5 columns truncated every question.
for ex in EXAMPLES:
    if st.button(ex, key=ex, use_container_width=True):
        st.session_state["q"] = ex

st.markdown('<div class="section-head"><b>اپنا مسئلہ لکھیں</b>'
            '<span class="gold-rule"></span></div>', unsafe_allow_html=True)
question = st.text_area("اپنا مسئلہ یا سوال یہاں لکھیں (اردو، رومن اردو یا انگریزی):",
                        key="q", height=110,
                        placeholder="مثلاً: police ne giraftar kar liya, mere haqooq kya hain?")

if st.button("جواب دیکھیں ⚖️", use_container_width=True):
    if not question.strip():
        st.warning("پہلے اپنا سوال لکھیں۔")
    else:
        with st.spinner("قانونی متن دیکھ کر جواب تیار ہو رہا ہے…"):
            sources = retrieve(question, extra_keywords=rewrite_query(question))
        if not sources:
            st.markdown('<div class="card">معذرت، آپ کے سوال سے متعلق کوئی آرٹیکل/دفعہ نہیں ملا۔ '
                        'سوال ذرا تفصیل سے لکھ کر دوبارہ کوشش کریں۔</div>', unsafe_allow_html=True)
        else:
            answer = None
            try:
                with st.spinner("قانونی متن دیکھ کر جواب تیار ہو رہا ہے…"):
                    answer = ask_groq(question, sources)
            except Exception:
                answer = None
            if answer:
                ur_part, en_part = answer, ""
                if "## Answer in English" in answer:
                    ur_part, en_part = answer.split("## Answer in English", 1)
                ur_part = clean_urdu_answer(
                    ur_part.replace("## آسان اردو میں جواب", "").strip())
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
                            '(API key شامل نہیں کی گئی)۔ نیچے آپ کے سوال سے متعلق اصل آرٹیکلز/دفعات '
                            'دیے گئے ہیں، انہیں پڑھ کر آپ خود بھی رہنمائی لے سکتے ہیں۔</div>',
                            unsafe_allow_html=True)
            st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
            with st.expander("📜 ماخذ آرٹیکلز/دفعات (تصدیق کے لیے اصل متن)"):
                for c in sources:
                    st.markdown(f"**{doc_label(c)}**")
                    if c["doc"] == "sindh":
                        st.caption(f"{c.get('version_note','')}  |  {c.get('source_url','')}")
                    st.markdown(f'<div class="source">{c["text"]}</div>', unsafe_allow_html=True)

st.markdown(
    f'<img class="law-img" src="data:image/webp;base64,{asset_b64("footer-court.webp")}" '
    'alt="عدالت کی عمارت اور ستون">',
    unsafe_allow_html=True)

st.markdown("""
<div class="footer-note">
قانون دوست — عام معلومات کے لیے۔ ماخذ: آئینِ پاکستان (وزارتِ قانون و انصاف، 2025ء، ستائیسویں ترمیم تک)،
UDHR 1948ء اور سندھ کے قوانین (Sindh Judicial Academy / Sindh Code — sindhlaws.gov.pk)۔</div>""", unsafe_allow_html=True)
