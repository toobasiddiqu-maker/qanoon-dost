# قانون دوست — Qanoon Dost

آئینِ پاکستان + UDHR پر مبنی قانونی معلومات کی ایپ (Streamlit + Groq RAG)۔
User apna masla Urdu / Roman Urdu / English mein likhta hai, app mutaliqa
articles dhoondh kar aasan Urdu mein jawab deti hai, article number ke sath,
aur asal source text bhi dikhati hai taake wakeel verify kar sake.

> ⚠️ Ye aam maloomat hai, legal advice nahi. Har jawab par disclaimer hai.

## Knowledge base (verified)

- **Constitution of Pakistan** — Government of Pakistan, Ministry of Law and
  Justice, **2025 edition, as amended up to the Twenty-Seventh Amendment**
  (Nov 2025). Source PDF: http://civitaslegal.pk/legal-desk/acts/constitution.pdf
  (archive copy of the official edition). Parsed and verified programmatically:
  **all Articles 1–280 present, plus 42 lettered articles**
  (2A, 9A, 10A, 19A, 25A, 63A, 96A, 140A, 152A, 165A, 175A–175L, 186A, 191A,
  202A, 203A–203J, 212A, 212B, 224A, 267A, 267B, 270A, 270B) = **322 article
  chunks** in `data/constitution.json`. Spot-checked: Art. 1, 9, 10A, 25, 25A,
  175 (Federal Constitutional Court — 27th Amendment), 280.
  Note: PDF text extraction may leave minor artifacts (footnote markers,
  marginal headings, bracketed amendment text) in some articles; the legal
  text itself is the official edition's. Lawyer testing ke liye source
  articles app mein expander mein dikhte hain.
- **UDHR** — Universal Declaration of Human Rights 1948, **all 30 articles +
  Preamble**, text from Yale Avalon Project
  (https://avalon.law.Yale.edu/20th_century/unrights.asp), verified 30/30,
  in `data/udhr.json`.
- Provincial / ordinary laws (Rent Act, family law, PPC waghera) shamil NAHI
  hain — app UI mein ye wazeh likha hai, aur AI ko hidayat hai ke aisi baat
  par saaf keh de ke ye in documents mein nahi hai.

## Font

UI Urdu script, RTL. Font chain: **'Jameel Noori Nastaleeq'** loaded via
jsDelivr CDN (`cdn.jsdelivr.net/npm/jameel-noori/...woff2`, fallback
`cdn.jsdelivr.net/gh/tariq-abdullah/urdu-web-font-CDN/...woff` — dono CDN
build ke waqt HTTP 200 verify hue), phir Google Fonts **'Noto Nastaliq Urdu'**
fallback. Yani asal mein Jameel Noori Nastaleeq hi load hota hai; agar CDN
kabhi band ho to Noto Nastaliq Urdu chalega.

## Deploy steps (Tooba ke liye — Roman Urdu)

1. **GitHub repo banao:** github.com par login karo (account
   `toobasiddiqu-maker`) → **New repository** → naam `qanoon-dost` →
   **Public** → Create. Phir is folder ki tamam files upload karo:
   `app.py`, `requirements.txt`, `README.md`, aur `data/` folder ki dono
   files (`constitution.json`, `udhr.json`). GitHub par **Add file → Upload
   files** se drag kar do (data folder ke liye pehle `data` naam ka folder
   banana hoga ya files ko `data/constitution.json` path se upload karna hoga).
2. **Streamlit Cloud:** share.streamlit.io par GitHub se login karo →
   **Create app** → repo `toobasiddiqu-maker/qanoon-dost`, branch `main`,
   main file `app.py` → **Deploy** dabao.
3. **Groq API key (Secret) dalo:** app ban jane ke baad **Manage app →
   Settings → Secrets** mein ye likho (apni asal key ke sath):
   ```
   GROQ_API_KEY = "tumhari-groq-key-yahan"
   ```
   Save karo, phir **Manage app → Reboot app** karo. Key kabhi chat ya
   screenshot mein share na karo.
4. App ka link wakeel sahab ko test ke liye bhej do.

Bina key ke bhi app chalegi — sirf source articles dikhenge, AI jawab nahi
ayega. Key dalte hi aasan Urdu jawab shuru ho jayega (model:
`openai/gpt-oss-120b`).

## Local test

```
pip install -r requirements.txt
streamlit run app.py
```
