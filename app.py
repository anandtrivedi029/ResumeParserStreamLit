# app.py
# ============================================================
# Streamlit Resume Parser — uses OpenAI structured outputs
# ============================================================
# Setup:
#   pip install streamlit openai pypdf python-docx pandas
# Run:
#   streamlit run app.py
# Notes:
#   - The UI lets users paste their own API key (not stored anywhere server-side).
#   - Downloads: JSON + CSVs for contact, skills, experience, education,
#                certifications, projects, publications, and an "ALL_CSVs.zip".
#   - Image-only PDFs need OCR (not included).
# ============================================================

import os
import io
import json
import tempfile
import zipfile
from datetime import datetime
from typing import Dict, Any, Tuple, List

import streamlit as st
import pandas as pd
from pypdf import PdfReader
from docx import Document
from openai import OpenAI

# ---------- Streamlit Page ----------
st.set_page_config(page_title="Resume Parser", page_icon="🧾", layout="wide")
st.title("🧾 Resume Parser")
st.caption("Upload a resume (PDF/DOCX/TXT), paste your API key, and export structured data as JSON/CSV.")

# ---------- Schema & Prompts ----------
def resume_json_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string"},
            "headline": {"type": "string"},
            "summary": {"type": "string"},
            "location": {"type": "string"},
            "contact": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "email": {"type": "string"},
                    "phone": {"type": "string"},
                    "linkedin": {"type": "string"},
                    "github": {"type": "string"},
                    "website": {"type": "string"}
                },
                "required": ["email", "phone", "linkedin", "github", "website"]
            },
            "skills": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "technical": {"type": "array", "items": {"type": "string"}},
                    "soft": {"type": "array", "items": {"type": "string"}},
                    "tools": {"type": "array", "items": {"type": "string"}},
                    "languages": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["technical", "soft", "tools", "languages"]
            },
            "experience": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "company": {"type": "string"},
                        "role": {"type": "string"},
                        "location": {"type": "string"},
                        "start_date": {"type": "string", "description": "YYYY-MM or YYYY"},
                        "end_date": {"type": "string", "description": "YYYY-MM or YYYY or 'Present'"},
                        "employment_type": {"type": "string"},
                        "achievements": {"type": "array", "items": {"type": "string"}},
                        "technologies": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["company", "role", "location", "start_date", "end_date",
                                 "employment_type", "achievements", "technologies"]
                }
            },
            "education": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "institution": {"type": "string"},
                        "degree": {"type": "string"},
                        "field": {"type": "string"},
                        "grade": {"type": "string"},
                        "start_date": {"type": "string", "description": "YYYY-MM or YYYY"},
                        "end_date": {"type": "string", "description": "YYYY-MM or YYYY"},
                        "location": {"type": "string"}
                    },
                    "required": ["institution", "degree", "field", "grade",
                                 "start_date", "end_date", "location"]
                }
            },
            "certifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "issuer": {"type": "string"},
                        "date": {"type": "string", "description": "YYYY-MM or YYYY"},
                        "url": {"type": "string"}
                    },
                    "required": ["name", "issuer", "date", "url"]
                }
            },
            "projects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "role": {"type": "string"},
                        "achievements": {"type": "array", "items": {"type": "string"}},
                        "technologies": {"type": "array", "items": {"type": "string"}},
                        "link": {"type": "string"}
                    },
                    "required": ["name", "description", "role", "achievements", "technologies", "link"]
                }
            },
            "publications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "title": {"type": "string"},
                        "venue": {"type": "string"},
                        "year": {"type": "string"},
                        "link": {"type": "string"}
                    },
                    "required": ["title", "venue", "year", "link"]
                }
            }
        },
        # With strict schemas, it’s simplest to require all top-level keys too.
        # The model can still output empty strings/arrays if the resume lacks data.
        "required": [
            "name", "headline", "summary", "location",
            "contact", "skills", "experience", "education",
            "certifications", "projects", "publications"
        ]
    }

SYSTEM_INSTRUCTION = (
    "You are an expert resume parser. Extract information ONLY from the provided resume text. "
    "Return STRICTLY valid JSON conforming to the provided schema. "
    'Normalize dates to "YYYY-MM" when possible; else "YYYY" or "Present". '
    "Put bullet points under 'achievements'. Deduplicate skills/technologies. "
    "If a field is missing, use empty strings or empty arrays appropriately. "
    "No explanations—JSON only."
)
USER_TASK_PREFIX = "Extract the candidate's details from this resume into the JSON schema. Resume text:\n\n"

# ---------- Sidebar: Key + Settings ----------
with st.sidebar:
    st.header("Settings")
    if "api_key" not in st.session_state:
        st.session_state.api_key = ""
    key_input = st.text_input("Paste API Key", value=st.session_state.api_key, type="password")
    col_k1, col_k2 = st.columns(2)
    with col_k1:
        if st.button("Save key"):
            st.session_state.api_key = key_input.strip()
            st.success("Key saved to session.")
    with col_k2:
        if st.button("Clear key"):
            st.session_state.api_key = ""
            st.info("Key cleared from session.")
    model_choice = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    st.markdown("---")
    st.caption("Keys are kept only in this session. They are not persisted or logged by this app.")

# ---------- File Upload ----------
def sniff_mime(filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"): return "application/pdf"
    if name.endswith(".docx"): return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if name.endswith(".doc"): return "application/msword"
    if name.endswith(".txt"): return "text/plain"
    return "application/octet-stream"

def read_text_from_file(upload_name: str, file_bytes: bytes) -> str:
    lname = upload_name.lower()
    try:
        if lname.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(file_bytes))
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n".join(pages)
        elif lname.endswith(".docx"):
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, upload_name)
                with open(path, "wb") as f:
                    f.write(file_bytes)
                doc = Document(path)
                return "\n".join(p.text for p in doc.paragraphs)
        else:
            return file_bytes.decode("utf-8", errors="ignore")
    except Exception as e:
        return f"(Text extraction failed locally: {e})"

def safe_clip(text: str, max_chars: int = 120_000) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-(max_chars // 2):]
    return head + "\n\n[...truncated...]\n\n" + tail

uploaded = st.file_uploader("Upload resume (PDF/DOCX/TXT)", type=["pdf", "docx", "doc", "txt"])

# ---------- OpenAI Call ----------
def parse_with_openai(resume_text: str, model_name: str) -> Tuple[Dict[str, Any], str]:
    if not st.session_state.api_key:
        raise RuntimeError("API key missing. Paste it in the sidebar and click 'Save key'.")
    client = OpenAI(api_key=st.session_state.api_key)

    schema = resume_json_schema()
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": USER_TASK_PREFIX + safe_clip(resume_text)},
        ],
        temperature=0.1,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "resume",
                "strict": True,
                "schema": schema,
            },
        },
    )
    raw = completion.choices[0].message.content or ""
    parsed = json.loads(raw)
    return parsed, raw

# ---------- Helpers: CSV/ZIP ----------
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

def make_zip(files: List[Tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fname, data in files:
            z.writestr(fname, data)
    buf.seek(0)
    return buf.read()

# ---------- UI Flow ----------
if uploaded:
    colA, colB = st.columns([1, 1])
    with colA:
        st.write("**File:**", uploaded.name)
        st.write(f"**Size:** {uploaded.size/1024:.1f} KB")
    with colB:
        st.write("**MIME (detected):**", sniff_mime(uploaded.name))

    with st.expander("Quick text preview (local)", expanded=False):
        preview_text = read_text_from_file(uploaded.name, uploaded.getvalue())
        st.text_area("Preview", preview_text, height=180)

    parse_btn = st.button("🔎 Parse resume", type="primary", disabled=not bool(st.session_state.api_key))

    if not st.session_state.api_key:
        st.info("Paste your API key in the sidebar, click **Save key**, then click **Parse resume**.")

    if parse_btn:
        with st.spinner("Extracting structured data..."):
            try:
                resume_text = read_text_from_file(uploaded.name, uploaded.getvalue())
                parsed, raw = parse_with_openai(resume_text, model_choice)
            except Exception as e:
                st.error(f"Parsing failed: {e}")
                st.stop()

        # ----- Header -----
        name = parsed.get("name") or "Unknown"
        headline = parsed.get("headline") or ""
        summary = parsed.get("summary") or ""
        contact = parsed.get("contact") or {}
        skills = parsed.get("skills") or {}
        st.success("Parsed successfully!")
        st.subheader(f"👤 {name}")
        if headline:
            st.caption(headline)

        # ----- Contact -----
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Email", contact.get("email", "") or "—")
        c2.metric("Phone", contact.get("phone", "") or "—")
        c3.metric("LinkedIn", contact.get("linkedin", "") or "—")
        c4.metric("GitHub", contact.get("github", "") or "—")
        c5.metric("Website", contact.get("website", "") or "—")

        if summary:
            st.markdown("### Summary")
            st.write(summary)

        # ----- Skills -----
        st.markdown("### Skills")
        sk_cols = st.columns(4)
        sk_cols[0].write("**Technical**")
        sk_cols[0].write(", ".join(skills.get("technical", []) or []) or "—")
        sk_cols[1].write("**Tools**")
        sk_cols[1].write(", ".join(skills.get("tools", []) or []) or "—")
        sk_cols[2].write("**Languages**")
        sk_cols[2].write(", ".join(skills.get("languages", []) or []) or "—")
        sk_cols[3].write("**Soft**")
        sk_cols[3].write(", ".join(skills.get("soft", []) or []) or "—")

        # ----- Tabular sections -----
        exp = parsed.get("experience", []) or []
        edu = parsed.get("education", []) or []
        certs = parsed.get("certifications", []) or []
        projects = parsed.get("projects", []) or []
        pubs = parsed.get("publications", []) or []

        # Experience table + bullets
        st.markdown("### Experience")
        exp_rows = []
        for e in exp:
            exp_rows.append({
                "Company": e.get("company", ""),
                "Role": e.get("role", ""),
                "Location": e.get("location", ""),
                "Start": e.get("start_date", ""),
                "End": e.get("end_date", ""),
                "EmploymentType": e.get("employment_type", ""),
                "Technologies": ", ".join(e.get("technologies", []) or [])
            })
        if exp_rows:
            st.dataframe(pd.DataFrame(exp_rows), use_container_width=True)
            for e in exp:
                st.markdown(f"**{e.get('role','')}** @ **{e.get('company','')}**  \n{e.get('start_date','')} — {e.get('end_date','')}")
                for bullet in e.get("achievements", []) or []:
                    st.markdown(f"- {bullet}")
                st.markdown("---")
        else:
            st.write("—")

        # Education
        st.markdown("### Education")
        edu_rows = [{
            "Institution": ed.get("institution",""),
            "Degree": ed.get("degree",""),
            "Field": ed.get("field",""),
            "Start": ed.get("start_date",""),
            "End": ed.get("end_date",""),
            "Grade": ed.get("grade",""),
            "Location": ed.get("location",""),
        } for ed in edu]
        st.dataframe(pd.DataFrame(edu_rows), use_container_width=True) if edu_rows else st.write("—")

        # Certifications
        st.markdown("### Certifications")
        cert_rows = [{
            "Name": c.get("name",""),
            "Issuer": c.get("issuer",""),
            "Date": c.get("date",""),
            "URL": c.get("url",""),
        } for c in certs]
        st.dataframe(pd.DataFrame(cert_rows), use_container_width=True) if cert_rows else st.write("—")

        # Projects
        st.markdown("### Projects")
        proj_rows = [{
            "Name": p.get("name",""),
            "Description": p.get("description",""),
            "Role": p.get("role",""),
            "Technologies": ", ".join(p.get("technologies",[]) or []),
            "Link": p.get("link",""),
        } for p in projects]
        if proj_rows:
            st.dataframe(pd.DataFrame(proj_rows), use_container_width=True)
            for p in projects:
                line = f"**{p.get('name','')}**"
                if p.get("link"): line += f" — {p['link']}"
                st.markdown(line)
                if p.get("description"): st.write(p["description"])
                for a in p.get("achievements", []) or []:
                    st.markdown(f"- {a}")
                if p.get("technologies"):
                    st.caption("Tech: " + ", ".join(p["technologies"]))
                st.markdown("---")
        else:
            st.write("—")

        # Publications
        st.markdown("### Publications")
        pub_rows = [{
            "Title": p.get("title",""),
            "Venue": p.get("venue",""),
            "Year": p.get("year",""),
            "Link": p.get("link",""),
        } for p in pubs]
        st.dataframe(pd.DataFrame(pub_rows), use_container_width=True) if pub_rows else st.write("—")

        # ---------- Downloads ----------
        st.markdown("### Download")

        # JSON
        parsed_json_str = json.dumps(parsed, indent=2, ensure_ascii=False)
        st.download_button(
            "⬇️ Download JSON",
            data=parsed_json_str,
            file_name=f"resume_parsed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

        # Contact CSV
        contact_df = pd.DataFrame([{
            "Name": parsed.get("name",""),
            "Headline": parsed.get("headline",""),
            "Summary": parsed.get("summary",""),
            "Location": parsed.get("location",""),
            "Email": contact.get("email",""),
            "Phone": contact.get("phone",""),
            "LinkedIn": contact.get("linkedin",""),
            "GitHub": contact.get("github",""),
            "Website": contact.get("website",""),
        }])
        contact_csv = df_to_csv_bytes(contact_df)
        st.download_button("⬇️ Contact.csv", contact_csv, file_name="Contact.csv", mime="text/csv")

        # Skills CSV (long format category,value)
        skills_long = []
        for cat in ["technical","tools","languages","soft"]:
            for val in (skills.get(cat, []) or []):
                skills_long.append({"Category": cat, "Value": val})
        skills_df = pd.DataFrame(skills_long)
        skills_csv = df_to_csv_bytes(skills_df)
        st.download_button("⬇️ Skills.csv", skills_csv, file_name="Skills.csv", mime="text/csv")

        # Other CSVs
        exp_csv = df_to_csv_bytes(pd.DataFrame(exp_rows))
        edu_csv = df_to_csv_bytes(pd.DataFrame(edu_rows))
        cert_csv = df_to_csv_bytes(pd.DataFrame(cert_rows))
        proj_csv = df_to_csv_bytes(pd.DataFrame(proj_rows))
        pub_csv = df_to_csv_bytes(pd.DataFrame(pub_rows))

        st.download_button("⬇️ Experience.csv", exp_csv, file_name="Experience.csv", mime="text/csv")
        st.download_button("⬇️ Education.csv", edu_csv, file_name="Education.csv", mime="text/csv")
        st.download_button("⬇️ Certifications.csv", cert_csv, file_name="Certifications.csv", mime="text/csv")
        st.download_button("⬇️ Projects.csv", proj_csv, file_name="Projects.csv", mime="text/csv")
        st.download_button("⬇️ Publications.csv", pub_csv, file_name="Publications.csv", mime="text/csv")

        # ZIP with everything
        files_for_zip = [
            ("Resume.json", parsed_json_str.encode("utf-8")),
            ("Contact.csv", contact_csv),
            ("Skills.csv", skills_csv),
            ("Experience.csv", exp_csv),
            ("Education.csv", edu_csv),
            ("Certifications.csv", cert_csv),
            ("Projects.csv", proj_csv),
            ("Publications.csv", pub_csv),
        ]
        zip_bytes = make_zip(files_for_zip)
        st.download_button(
            "⬇️ ALL_CSVs.zip",
            data=zip_bytes,
            file_name=f"resume_csvs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
            mime="application/zip"
        )

        # Raw JSON (debug)
        with st.expander("Raw JSON (debug)"):
            st.code(parsed_json_str, language="json")
