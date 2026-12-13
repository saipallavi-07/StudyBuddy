
import streamlit as st
import json
import hashlib
import os
from pathlib import Path
from datetime import datetime
import time
from io import BytesIO

from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai import types

from prompts import build_system_prompt, explain_concept, quiz_me
from conversation import Conversation

from rag import (
    load_note_documents,
    build_index_from_texts,
    answer_question
)


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.5-flash-lite"

MAX_FILE_SIZE = 1 * 1024 * 1024
MAX_PROMPT_CHARACTERS = 16000
MAX_NOTE_CHARACTERS = 12000
MAX_PDF_PAGES = 20

FEEDBACK_PATH = BASE_DIR / "feedback.json"
HISTORY_PATH = BASE_DIR / "conversation_history.json"
EVAL_PATH = BASE_DIR / "eval_questions.json"

APP_TITLE = "StudyBuddy"


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="StudyBuddy | AI Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --sb-bg: #0b1020;
        --sb-panel: #131b2e;
        --sb-panel-2: #19243b;
        --sb-border: #293650;
        --sb-text: #edf2ff;
        --sb-muted: #a4b0c8;
        --sb-purple: #9b8cff;
        --sb-blue: #65b8f5;
        --sb-green: #65d6b2;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--sb-text);
    }

    .stApp {
        background:
            radial-gradient(ellipse at 8% 0%, rgba(104, 83, 220, .18), transparent 32%),
            radial-gradient(ellipse at 95% 15%, rgba(47, 143, 186, .12), transparent 30%),
            linear-gradient(135deg, #0b1020 0%, #0e1628 55%, #0a1321 100%);
        color: var(--sb-text);
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background: transparent;
    }

    .block-container {
        max-width: 1380px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 16, 32, .86);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101a2d 0%, #11182a 100%);
        border-right: 1px solid var(--sb-border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }

    [data-testid="stSidebar"] * {
        color: var(--sb-text) !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: .25rem;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 11px;
        padding: .45rem .6rem;
        font-weight: 600;
        transition: background .18s ease, transform .18s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(155, 140, 255, .12);
        transform: translateX(2px);
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(155, 140, 255, .20), rgba(101, 184, 245, .09));
        box-shadow: inset 3px 0 0 var(--sb-purple);
    }

    .main-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2.1rem, 4vw, 3rem);
        line-height: 1.05;
        font-weight: 700;
        letter-spacing: -1.7px;
        margin: 0;
        color: #f4f6ff !important;
    }

    .sub-heading {
        color: var(--sb-muted) !important;
        font-size: 1rem;
        margin-top: .55rem;
    }

    h1, h2, h3, h4, p, li, label,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: var(--sb-text);
    }

    [data-testid="stCaptionContainer"],
    .stCaption,
    small {
        color: var(--sb-muted) !important;
    }

    .hero-panel {
        position: relative;
        overflow: hidden;
        padding: 1.8rem 1.9rem;
        border: 1px solid #35436a;
        border-radius: 22px;
        background:
            radial-gradient(circle at 90% 10%, rgba(101, 184, 245, .16), transparent 30%),
            linear-gradient(115deg, #1b2340 0%, #172b40 100%);
        box-shadow: 0 18px 45px rgba(0, 0, 0, .22);
        animation: riseIn .5s ease both;
    }

    .hero-kicker {
        color: #8de0cb !important;
        text-transform: uppercase;
        letter-spacing: 1.8px;
        font-size: .72rem;
        font-weight: 800;
    }

    .hero-title {
        color: #f4f6ff !important;
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.65rem, 3vw, 2.35rem);
        font-weight: 700;
        margin: .4rem 0;
    }

    .hero-copy {
        color: #c0cbe0 !important;
        max-width: 720px;
        margin-bottom: 0;
        line-height: 1.65;
    }

    .feature-card {
        min-height: 142px;
        padding: 1.2rem 1.25rem;
        border-radius: 17px;
        border: 1px solid var(--sb-border);
        background: linear-gradient(145deg, rgba(25, 36, 59, .98), rgba(18, 27, 46, .98));
        box-shadow: 0 10px 26px rgba(0, 0, 0, .16);
        transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
        animation: riseIn .45s ease both;
    }

    .feature-card:hover {
        transform: translateY(-3px);
        border-color: #7167b8;
        box-shadow: 0 15px 30px rgba(0, 0, 0, .24);
    }

    .feature-card h3 {
        color: #f1f4ff !important;
        margin: 0 0 .55rem;
        font-size: 1.08rem;
    }

    .feature-card p, .muted {
        color: var(--sb-muted) !important;
        font-size: .9rem;
        margin: 0;
        line-height: 1.55;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #19243a, #141e32);
        border: 1px solid var(--sb-border);
        padding: 1rem 1.1rem;
        border-radius: 16px;
        box-shadow: 0 8px 22px rgba(0, 0, 0, .16);
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: var(--sb-muted) !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #f3f6ff !important;
    }

    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] button {
        min-height: 2.65rem;
        border-radius: 11px !important;
        border: 1px solid #7568c7 !important;
        background: linear-gradient(110deg, #6658bd 0%, #347f9d 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        padding: .6rem 1rem !important;
        box-shadow: 0 6px 16px rgba(0, 0, 0, .2);
        transition: transform .18s ease, filter .18s ease;
    }

    .stButton > button p,
    .stDownloadButton > button p,
    [data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
        font-weight: 700 !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-2px);
        filter: brightness(1.1);
    }

    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox [data-baseweb="select"],
    .stMultiSelect [data-baseweb="select"],
    [data-testid="stChatInput"] textarea {
        border-radius: 11px !important;
        background: #111b2d !important;
        color: #f1f4ff !important;
        border-color: #35435f !important;
    }

    input::placeholder, textarea::placeholder {
        color: #8290aa !important;
    }

    [data-testid="stChatMessage"] {
        border: 1px solid var(--sb-border);
        border-radius: 16px;
        background: rgba(20, 30, 50, .92);
        color: var(--sb-text);
        padding: .9rem 1rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, .14);
        animation: riseIn .25s ease both;
    }

    [data-testid="stChatInput"] {
        border-radius: 15px;
        border: 1px solid #35435f;
        background: #111b2d !important;
    }

    [data-testid="stChatInput"] button {
        color: var(--sb-purple) !important;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--sb-border);
        border-radius: 13px;
        background: rgba(19, 29, 48, .72);
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: var(--sb-text) !important;
    }

    /* Keep Streamlit alerts readable in the dark theme. */
    [data-testid="stAlert"],
    [data-testid="stAlert"] > div,
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
        background: #17243a !important;
        color: #eaf0ff !important;
        border: 1px solid #354766 !important;
        border-radius: 14px !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div {
        color: #eaf0ff !important;
    }

    [data-testid="stAlert"][kind="info"] {
        background: linear-gradient(110deg, #182943, #1b2941) !important;
        border-left: 4px solid #65b8f5 !important;
    }

    /* Streamlit's chat composer is rendered in a separate bottom container. */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {
        background: rgba(11, 16, 32, .97) !important;
        border-top: 1px solid #293650 !important;
        backdrop-filter: blur(16px);
    }

    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] textarea {
        background: #121d31 !important;
        color: #f1f4ff !important;
        border: 1px solid #3b4b6c !important;
        border-radius: 14px !important;
    }

    [data-testid="stChatInput"] textarea {
        caret-color: #a99bff !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #91a0ba !important;
    }

    [data-testid="stChatInput"] button {
        background: #6658bd !important;
        border-radius: 10px !important;
    }

    /* A welcoming empty state for a new chat. */
    .chat-welcome {
        max-width: 760px;
        margin: 2.4rem auto 3rem;
        padding: 2rem;
        text-align: center;
        border: 1px solid #2e3c5a;
        border-radius: 22px;
        background:
            radial-gradient(circle at 50% 0%, rgba(128, 111, 255, .16), transparent 48%),
            linear-gradient(145deg, #17233a, #121c30);
        box-shadow: 0 16px 38px rgba(0, 0, 0, .2);
    }

    .chat-welcome-icon {
        display: inline-flex;
        width: 58px;
        height: 58px;
        align-items: center;
        justify-content: center;
        border-radius: 18px;
        background: linear-gradient(135deg, #6d5ed0, #347f9d);
        color: white !important;
        font-size: 1.7rem;
        margin-bottom: .8rem;
    }

    .chat-welcome h3 {
        color: #f4f6ff !important;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.55rem;
        margin: .2rem 0 .55rem;
    }

    .chat-welcome p {
        color: #aebbd2 !important;
        margin: 0;
        line-height: 1.65;
    }

    /* Dark, readable upload dropzone */
    [data-testid="stFileUploader"],
    [data-testid="stFileUploader"] > section,
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] > div {
        border: 1px dashed #526184 !important;
        border-radius: 15px !important;
        background: #17243a !important;
        color: #eaf0ff !important;
    }
    [data-testid="stFileUploader"] { padding: .65rem !important; }
    [data-testid="stFileUploader"] * { color: #eaf0ff !important; }
    [data-testid="stFileUploader"] button {
        background: #273653 !important;
        color: #f4f6ff !important;
        border: 1px solid #526184 !important;
        border-radius: 9px !important;
    }

    /* Improve contrast and wrapping for generated Markdown in all pages. */
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stMarkdownContainer"] h5,
    [data-testid="stMarkdownContainer"] h6 {
        color: #eeeaff !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
        line-height: 1.4 !important;
        margin-top: 1rem !important;
        margin-bottom: .6rem !important;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] blockquote {
        color: #d5deef !important;
        line-height: 1.75 !important;
        overflow-wrap: anywhere;
        word-break: normal;
    }
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stMarkdownContainer"] b { color: #ffffff !important; }
    [data-testid="stMarkdownContainer"] code {
        color: #c9bdff !important;
        background: #202b43 !important;
        border: 1px solid #35435f;
        border-radius: 5px;
        padding: .12rem .32rem;
    }
    [data-testid="stMarkdownContainer"] pre {
        background: #0b1424 !important;
        border: 1px solid #35435f !important;
        border-radius: 12px !important;
        max-width: 100%;
        overflow-x: auto;
    }
    [data-testid="stMarkdownContainer"] pre code {
        color: #dce8ff !important;
        background: transparent !important;
        border: 0;
    }
    [data-testid="stMarkdownContainer"] a { color: #91cfff !important; }
    [data-testid="stMarkdownContainer"] blockquote {
        border-left: 3px solid #8e7dff !important;
        background: #17243a;
        border-radius: 0 10px 10px 0;
        padding: .55rem .85rem;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        max-width: 100%;
        overflow-wrap: anywhere;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > :first-child {
        margin-top: .1rem !important;
    }

    /* Distinct page intro panels and small section labels. */
    .history-intro, .notes-intro {
        padding: 1rem 1.2rem;
        border: 1px solid #2e3d5c;
        border-radius: 15px;
        background: linear-gradient(120deg, #192640, #142136);
        color: #c2cde1 !important;
        line-height: 1.7;
        margin: .4rem 0 1.15rem;
    }
    .page-section-label {
        color: #a99bff !important;
        font-size: .75rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1.3px;
        margin: .85rem 0 .5rem;
    }

    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #8e7dff, #5dbce8);
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background: #172238 !important;
        color: #f1f4ff !important;
    }

    [role="option"] {
        color: #f1f4ff !important;
    }

    hr {
        border-color: #293650;
    }

    @keyframes riseIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @media (prefers-reduced-motion: reduce) {
        *, *:before, *:after {
            animation: none !important;
            transition: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)


# SESSION STATE
# =====================================================

def initialize_state():

    defaults = {
        "messages": [],
        "subject": "",
        "conversation": None,
        "note_index": None,
        "index_signature": None,
        "rag_messages": [],
        "feedback_status": {},
        "quiz_data": None,
        "quiz_topic": "",
        "flashcards": [],
        "flashcard_answers": {},
        "summary_result": "",
        "last_page": "Dashboard"
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state.conversation is None:
        st.session_state.conversation = Conversation(
            system_prompt=build_system_prompt(
                st.session_state.subject
            ),
            max_messages=10
        )


initialize_state()


# =====================================================
# GEMINI CLIENT — NO AUTOMATIC PAID FALLBACK
# =====================================================

@st.cache_resource
def get_gemini_client():

    if not GEMINI_API_KEY:
        return None

    return genai.Client(api_key=GEMINI_API_KEY)


def generate_ai_response(
    prompt,
    history=None,
    system_instruction=None
):
    """
    Gemini-only generation with bounded retries for temporary failures.
    Quota-exhaustion errors are reported immediately; no paid fallback is used.
    """

    client = get_gemini_client()

    if client is None:
        return None, "GEMINI_API_KEY is missing in your .env file."

    if not isinstance(prompt, str) or not prompt.strip():
        return None, "Please enter a valid prompt."

    if len(prompt) > MAX_PROMPT_CHARACTERS:
        return None, "The request is too long. Please shorten it."

    history = history or []
    contents = []

    for message in history:
        role = message.get("role")
        content = message.get("content", "")

        if role == "user" and content:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=content)]
                )
            )
        elif role == "assistant" and content:
            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=content)]
                )
            )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt)]
        )
    )

    config = types.GenerateContentConfig(
        system_instruction=(
            system_instruction
            or build_system_prompt(st.session_state.subject)
        ),
        temperature=0.5
    )

    # Retry only temporary service/network failures. A quota-exhausted
    # response will not improve by repeatedly sending the same request.
    max_attempts = 3

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=config
            )

            answer = response.text

            if answer and answer.strip():
                return answer.strip(), None

            return None, "Gemini returned an empty response. Please try again."

        except Exception as error:
            error_text = str(error).lower()

            is_quota_error = (
                "quota" in error_text
                or "billing" in error_text
                or "resource_exhausted" in error_text
                or "exceeded your current quota" in error_text
            )

            if "429" in error_text or is_quota_error:
                return None, (
                    "Gemini's free API limit has been reached. "
                    "Wait for the quota to reset, then try again. "
                    "No paid provider or fallback was used."
                )

            is_temporary_error = any(
                marker in error_text
                for marker in (
                    "503", "502", "504", "500",
                    "unavailable", "overloaded",
                    "deadline exceeded", "timed out",
                    "timeout", "connection reset",
                    "connection error", "temporarily"
                )
            )

            if is_temporary_error and attempt < max_attempts - 1:
                time.sleep(1.5 * (attempt + 1))
                continue

            if is_temporary_error:
                return None, (
                    "Gemini is temporarily unavailable after "
                    f"{max_attempts} attempts. Please wait a little and retry."
                )

            # Keep the diagnostic useful without exposing a long traceback.
            diagnostic = str(error).strip().replace("\\n", " ")
            if len(diagnostic) > 240:
                diagnostic = diagnostic[:237] + "..."

            return None, (
                "The Gemini request failed. Check your connection and API "
                f"configuration. Details: {diagnostic or type(error).__name__}"
            )

    return None, "Gemini could not complete the request. Please try again."


# =====================================================
# RESPONSE PARSER
# =====================================================

def parse_json_response(response):

    if not response:
        return None

    cleaned = response.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1)
        cleaned = cleaned.replace("```", "").strip()

    try:
        return json.loads(cleaned)

    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start != -1 and end != -1:

        try:
            return json.loads(cleaned[start:end + 1])

        except json.JSONDecodeError:
            return None

    return None


# =====================================================
# GUARDRAILS
# =====================================================

BLOCKED_TERMS = [
    "self-harm",
    "suicide",
    "bomb making",
    "build a bomb",
    "make explosives",
    "weapon construction",
    "make a weapon",
    "poison someone",
    "malware",
    "steal passwords"
]


def check_guardrail(question):

    normalized = question.lower()

    for term in BLOCKED_TERMS:

        if term in normalized:
            return False

    return True


GUARDRAIL_MESSAGE = (
    "I'm sorry, but I can't help with that request. "
    "I can help with safe educational and study-related topics."
)


# =====================================================
# NOTES MANAGEMENT — WEEK 3
# =====================================================

def get_all_documents(uploaded_files):

    documents = {}
    errors = []

    try:
        documents.update(load_note_documents())

    except FileNotFoundError:
        pass

    for uploaded_file in uploaded_files:

        filename = Path(uploaded_file.name).name
        extension = Path(filename).suffix.lower()

        if extension not in (".txt", ".pdf"):
            errors.append(f"{filename}: Only TXT and PDF files are supported.")
            continue

        file_bytes = uploaded_file.getvalue()

        if len(file_bytes) > MAX_FILE_SIZE:
            errors.append(f"{filename}: Maximum file size is 1 MB.")
            continue

        if extension == ".txt":
            try:
                content = file_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                errors.append(f"{filename}: Invalid UTF-8 text file.")
                continue

        else:
            # PDF text is extracted locally. This step does not call an AI API.
            try:
                reader = PdfReader(BytesIO(file_bytes))

                if reader.is_encrypted:
                    errors.append(f"{filename}: Password-protected PDFs are not supported.")
                    continue

                if len(reader.pages) > MAX_PDF_PAGES:
                    errors.append(
                        f"{filename}: Maximum {MAX_PDF_PAGES} pages are supported per PDF."
                    )
                    continue

                extracted_pages = []
                for page_number, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        extracted_pages.append(
                            f"\\n[Page {page_number}]\\n{page_text}"
                        )

                content = "\\n".join(extracted_pages)

                if not content.strip():
                    errors.append(
                        f"{filename}: No selectable text found. "
                        "Scanned/image-only PDFs are not supported yet."
                    )
                    continue

            except Exception as error:
                errors.append(
                    f"{filename}: Could not read this PDF ({type(error).__name__})."
                )
                continue

        if not content.strip():
            errors.append(f"{filename}: File is empty.")
            continue

        # Keep each uploaded document bounded before it reaches the embedding pipeline.
        if len(content) > MAX_NOTE_CHARACTERS:
            content = content[:MAX_NOTE_CHARACTERS]
            errors.append(
                f"{filename}: Text was limited to {MAX_NOTE_CHARACTERS:,} characters "
                "to help control API usage."
            )

        documents[f"uploaded_{filename}"] = content

    documents = {
        name: content
        for name, content in documents.items()
        if isinstance(content, str) and content.strip()
    }

    return documents, errors


def calculate_signature(documents):

    digest = hashlib.sha256()

    for filename in sorted(documents):

        digest.update(filename.encode("utf-8"))
        digest.update(documents[filename].encode("utf-8"))

    return digest.hexdigest()


def notes_are_ready(signature):

    return (
        st.session_state.note_index is not None
        and st.session_state.index_signature == signature
    )


# =====================================================
# FEEDBACK — WEEK 4
# =====================================================

def save_feedback(message_number, feedback):

    existing = []

    if FEEDBACK_PATH.exists():

        try:
            with open(FEEDBACK_PATH, "r", encoding="utf-8") as file:
                existing = json.load(file)

            if not isinstance(existing, list):
                existing = []

        except (OSError, json.JSONDecodeError):
            existing = []

    existing.append({
        "timestamp": datetime.now().isoformat(),
        "message_number": message_number,
        "feedback": feedback
    })

    with open(FEEDBACK_PATH, "w", encoding="utf-8") as file:
        json.dump(existing, file, indent=2)


# =====================================================
# CONVERSATION SAVE / LOAD — WEEK 2
# =====================================================

def save_conversation():

    data = {
        "subject": st.session_state.subject,
        "messages": st.session_state.messages
    }

    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def load_conversation():

    if not HISTORY_PATH.exists():
        return False, "No saved conversation was found."

    try:

        with open(HISTORY_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        messages = data.get("messages", [])

        if not isinstance(messages, list):
            return False, "The saved conversation format is invalid."

        st.session_state.subject = data.get("subject", "")
        st.session_state.messages = messages

        st.session_state.conversation = Conversation(
            system_prompt=build_system_prompt(
                st.session_state.subject
            ),
            max_messages=10
        )

        for message in messages:

            if message.get("role") in ("user", "assistant"):
                st.session_state.conversation.add_message(
                    message["role"],
                    message.get("content", "")
                )

        return True, "Conversation loaded successfully."

    except (OSError, json.JSONDecodeError, AttributeError):
        return False, "Could not load the saved conversation."


def clear_conversation():

    st.session_state.messages = []
    st.session_state.feedback_status = {}

    st.session_state.conversation = Conversation(
        system_prompt=build_system_prompt(
            st.session_state.subject
        ),
        max_messages=10
    )


def navigate_to_page(page_name):
    """Update the sidebar radio selection before Streamlit reruns the page."""
    st.session_state.page_navigation = page_name


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<p class="main-heading">StudyBuddy</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-heading">'
    'Your AI-powered study companion | Learn • Practice • Revise'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

PAGES = [
    "Dashboard",
    "AI Chat",
    "Explain Concepts",
    "Quiz",
    "Summarizer",
    "Flashcards",
    "My Notes (RAG)",
    "Evaluation",
    "Conversation History"
]

with st.sidebar:

    st.title("📚 StudyBuddy")

    page = st.radio(
        "Navigation",
        PAGES,
        label_visibility="collapsed",
        key="page_navigation"
    )

    st.divider()

    st.markdown("### 🎯 Subject Focus")

    new_subject = st.text_input(
        "Current subject",
        value=st.session_state.subject,
        placeholder="Example: Python, DBMS, Java"
    )

    if st.button("Update Subject", use_container_width=True):

        st.session_state.subject = new_subject.strip()

        st.session_state.conversation.update_system_prompt(
            build_system_prompt(st.session_state.subject)
        )

        st.success("Subject focus updated.")
        st.rerun()

    st.caption(
        "Current mode: "
        + (st.session_state.subject or "General Study")
    )

    st.divider()

    st.markdown("### 💾 Conversation")

    col_save, col_load = st.columns(2)

    with col_save:

        if st.button("Save", use_container_width=True):

            try:
                save_conversation()
                st.success("Saved.")

            except OSError:
                st.error("Could not save conversation.")

    with col_load:

        if st.button("Load", use_container_width=True):

            success, message = load_conversation()

            if success:
                st.success(message)
                st.rerun()
            else:
                st.warning(message)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        clear_conversation()
        st.rerun()

    st.divider()

    st.caption("StudyBuddy | SkillMe Generative AI Internship")


# =====================================================
# DISCLAIMER
# =====================================================

st.info(
    "⚠️ AI Disclaimer: StudyBuddy generates answers using AI. "
    "Responses may be incorrect or incomplete. "
    "Verify important information with reliable study material. "
    "Notes-based answers are limited to the notes you provide."
)


# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        """
        <section class="hero-panel">
            <div class="hero-kicker">YOUR PERSONAL LEARNING SPACE</div>
            <div class="hero-title">Learn smarter. One step at a time. ✨</div>
            <p class="hero-copy">Ask questions, understand tricky concepts, practise with quizzes,
            and turn your notes into a study advantage.</p>
        </section>
        """,
        unsafe_allow_html=True
    )
    st.write("")
    st.subheader("Your study overview")

    total_messages = len(st.session_state.messages)
    user_questions = sum(
        1 for item in st.session_state.messages
        if item.get("role") == "user"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Conversation Messages", total_messages)
    col2.metric("Questions Asked", user_questions)
    col3.metric(
        "Subject Focus",
        st.session_state.subject or "General"
    )

    st.divider()

    st.subheader("Your Learning Tools")

    cards = [
        ("💬 AI Chat", "Ask questions and continue a natural study conversation.", "AI Chat"),
        ("📘 Explain Concepts", "Break difficult topics into simple explanations.", "Explain Concepts"),
        ("📝 Quiz", "Practise with multiple-choice questions.", "Quiz"),
        ("📄 Summarizer", "Turn lengthy notes into clear revision material.", "Summarizer"),
        ("🗂️ Flashcards", "Remember key ideas with quick revision cards.", "Flashcards"),
        ("🔎 My Notes (RAG)", "Ask questions using your own TXT and PDF notes.", "My Notes (RAG)"),
        ("📊 Evaluation", "Check the quality tests for StudyBuddy.", "Evaluation"),
        ("🕘 Conversation History", "Return to your saved study conversation.", "Conversation History")
    ]

    for start in range(0, len(cards), 2):
        col1, col2 = st.columns(2)
        for column, item in zip([col1, col2], cards[start:start + 2]):
            with column:
                st.markdown(
                    f"""
                    <div class="feature-card">
                        <h3>{item[0]}</h3>
                        <p>{item[1]}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.button(
                    f"Open {item[2]}  →",
                    key=f"open_{item[2]}",
                    use_container_width=True,
                    on_click=navigate_to_page,
                    args=(item[2],)
                )
        st.write("")


# =====================================================
# AI CHAT — WEEK 1 + WEEK 2
# =====================================================

elif page == "AI Chat":

    st.subheader("💬 AI Study Chat")

    st.caption(
        "Ask study-related questions and continue with follow-up questions."
    )

    if not st.session_state.messages:
        st.markdown(
            '''
            <section class="chat-welcome">
                <div class="chat-welcome-icon">✦</div>
                <h3>What would you like to learn today?</h3>
                <p>Ask a question, explore a difficult concept, or start with a topic from your current subject.</p>
            </section>
            ''',
            unsafe_allow_html=True
        )

    if not GEMINI_API_KEY:
        st.warning("Add GEMINI_API_KEY to your .env file to use AI features.")

    for message_number, message in enumerate(
        st.session_state.messages
    ):

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                sources = message.get("sources", [])

                if sources:
                    st.caption("📖 Sources: " + ", ".join(sources))

                feedback_key = str(message_number)

                if feedback_key not in st.session_state.feedback_status:

                    col1, col2, _ = st.columns([1, 1, 6])

                    with col1:

                        if st.button("👍", key=f"like_{message_number}"):

                            try:
                                save_feedback(message_number, "positive")
                                st.session_state.feedback_status[feedback_key] = "positive"
                                st.rerun()

                            except OSError:
                                st.warning("Could not save feedback.")

                    with col2:

                        if st.button("👎", key=f"dislike_{message_number}"):

                            try:
                                save_feedback(message_number, "negative")
                                st.session_state.feedback_status[feedback_key] = "negative"
                                st.rerun()

                            except OSError:
                                st.warning("Could not save feedback.")

                else:
                    st.caption("Thank you for your feedback!")

    question = st.chat_input("Ask StudyBuddy a study question...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        answer = ""
        error = None

        if not check_guardrail(question):
            answer = GUARDRAIL_MESSAGE

        else:

            history = st.session_state.conversation.get_messages()

            with st.chat_message("assistant"):

                with st.spinner("StudyBuddy is thinking..."):

                    answer, error = generate_ai_response(
                        question,
                        history=history
                    )

                if error:
                    st.error(error)
                    answer = (
                        "I couldn't complete that request. "
                        "Please check the error above and try again."
                    )
                else:
                    st.markdown(answer)

        # Keep the visible exchange in the chat transcript. Only add
        # successful AI exchanges to the model context for future turns.
        if not error:
            st.session_state.conversation.add_message("user", question)
            st.session_state.conversation.add_message("assistant", answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": []
        })

        st.rerun()


# =====================================================
# EXPLAIN CONCEPTS — WEEK 2
# =====================================================

elif page == "Explain Concepts":

    st.subheader("📘 Explain Concepts")

    topic = st.text_input(
        "Enter a concept",
        placeholder="Example: Object-Oriented Programming"
    )

    if st.button("Explain Concept", type="primary"):

        if not topic.strip():
            st.warning("Please enter a topic.")

        elif not check_guardrail(topic):
            st.warning(GUARDRAIL_MESSAGE)

        else:

            prompt = explain_concept(topic)

            with st.spinner("Preparing your explanation..."):

                answer, error = generate_ai_response(prompt)

            if error:
                st.error(error)

            else:
                st.markdown("### Explanation")
                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Explanation: {topic}\n\n{answer}",
                    "sources": []
                })


# =====================================================
# QUIZ — WEEK 1
# =====================================================

elif page == "Quiz":

    st.subheader("📝 Quiz Generator")

    topic = st.text_input(
        "Quiz topic",
        placeholder="Example: Python Lists"
    )

    number_of_questions = st.slider(
        "Number of questions",
        min_value=3,
        max_value=10,
        value=5
    )

    if st.button("Generate Quiz", type="primary"):

        if not topic.strip():
            st.warning("Enter a quiz topic.")

        elif not check_guardrail(topic):
            st.warning(GUARDRAIL_MESSAGE)

        else:

            prompt = quiz_me(topic, number_of_questions)

            with st.spinner("Generating your quiz..."):

                answer, error = generate_ai_response(
                    prompt,
                    system_instruction=(
                        "You are an educational quiz generator. "
                        "Return valid JSON only."
                    )
                )

            if error:
                st.error(error)

            else:

                data = parse_json_response(answer)

                questions = (
                    data.get("questions", [])
                    if isinstance(data, dict)
                    else []
                )

                valid_questions = []

                for item in questions:

                    if not isinstance(item, dict):
                        continue

                    options = item.get("options")
                    correct = item.get("answer")

                    if (
                        isinstance(item.get("question"), str)
                        and isinstance(options, list)
                        and len(options) == 4
                        and all(isinstance(x, str) for x in options)
                        and isinstance(correct, int)
                        and not isinstance(correct, bool)
                        and correct in range(4)
                    ):
                        valid_questions.append(item)

                if not valid_questions:
                    st.error("The generated quiz format was invalid. Please retry.")

                else:
                    st.session_state.quiz_data = valid_questions
                    st.session_state.quiz_topic = topic
                    st.success(f"Generated {len(valid_questions)} questions.")

    if st.session_state.quiz_data:

        st.divider()
        st.markdown(f"### Quiz: {st.session_state.quiz_topic}")

        submitted_answers = {}

        with st.form("quiz_form"):

            for index, item in enumerate(st.session_state.quiz_data):

                st.markdown(
                    f"**Question {index + 1}. {item['question']}**"
                )

                selected = st.radio(
                    "Choose your answer:",
                    item["options"],
                    key=f"quiz_{index}",
                    index=None
                )

                submitted_answers[index] = selected

                st.write("")

            submitted = st.form_submit_button("Submit Quiz")

        if submitted:

            score = 0

            for index, item in enumerate(st.session_state.quiz_data):

                correct_option = item["options"][item["answer"]]
                selected_option = submitted_answers[index]

                if selected_option == correct_option:
                    score += 1

            total = len(st.session_state.quiz_data)

            st.metric("Your Score", f"{score}/{total}")

            st.progress(score / total)

            for index, item in enumerate(st.session_state.quiz_data):

                correct_option = item["options"][item["answer"]]
                selected_option = submitted_answers[index]

                if selected_option == correct_option:
                    st.success(f"Question {index + 1}: Correct")

                else:
                    st.error(
                        f"Question {index + 1}: Correct answer — "
                        f"{correct_option}"
                    )

                if item.get("explanation"):
                    st.caption(item["explanation"])


# =====================================================
# SUMMARIZER — WEEK 1
# =====================================================

elif page == "Summarizer":

    st.subheader("📄 Study Notes Summarizer")

    notes_text = st.text_area(
        "Paste your study notes",
        height=250,
        max_chars=MAX_NOTE_CHARACTERS,
        placeholder="Paste your notes here..."
    )

    summary_style = st.selectbox(
        "Summary style",
        [
            "Short summary",
            "Detailed summary",
            "Bullet points",
            "Important definitions"
        ]
    )

    style_instructions = {
        "Short summary": "Create a short and clear summary.",
        "Detailed summary": "Create a detailed summary with important points.",
        "Bullet points": "Summarize using organized bullet points.",
        "Important definitions": "Extract and explain important definitions."
    }

    if st.button("Summarize Notes", type="primary"):

        if not notes_text.strip():
            st.warning("Paste your notes first.")

        else:

            prompt = f"""
Summarize the following study notes.

Subject: {st.session_state.subject or "General"}

Instructions:
{style_instructions[summary_style]}

Requirements:
- Preserve important facts.
- Use simple student-friendly language.
- Do not invent information.
- Organize the answer clearly.

STUDY NOTES:
{notes_text}
"""

            with st.spinner("Creating your summary..."):

                answer, error = generate_ai_response(
                    prompt,
                    system_instruction=(
                        "You are a study-notes summarization assistant. "
                        "Summarize accurately without adding unsupported facts."
                    )
                )

            if error:
                st.error(error)

            else:
                st.session_state.summary_result = answer

    if st.session_state.summary_result:

        st.divider()
        st.markdown("### Your Summary")
        st.markdown(st.session_state.summary_result)


# =====================================================
# FLASHCARDS — WEEK 1
# =====================================================

elif page == "Flashcards":

    st.subheader("🗂️ Flashcard Generator")

    topic = st.text_input(
        "Flashcard topic",
        placeholder="Example: DBMS Normalization"
    )

    if st.button("Generate Flashcards", type="primary"):

        if not topic.strip():
            st.warning("Enter a topic.")

        elif not check_guardrail(topic):
            st.warning(GUARDRAIL_MESSAGE)

        else:

            prompt = f"""
Create exactly 8 educational flashcards.

Topic: {topic}
Subject: {st.session_state.subject or "General"}

Return ONLY valid JSON:

{{
  "flashcards": [
    {{
      "question": "Question",
      "answer": "Answer"
    }}
  ]
}}

Rules:
- Generate exactly 8 useful question-answer cards.
- Keep questions clear and answers concise.
- Do not include markdown outside JSON.
"""

            with st.spinner("Creating flashcards..."):

                answer, error = generate_ai_response(
                    prompt,
                    system_instruction=(
                        "You create clear educational flashcards. "
                        "Return valid JSON only."
                    )
                )

            if error:
                st.error(error)

            else:

                data = parse_json_response(answer)
                cards = data.get("flashcards", []) if isinstance(data, dict) else []

                valid_cards = [
                    card for card in cards
                    if isinstance(card, dict)
                    and isinstance(card.get("question"), str)
                    and isinstance(card.get("answer"), str)
                    and card["question"].strip()
                    and card["answer"].strip()
                ]

                if not valid_cards:
                    st.error("Could not generate valid flashcards.")

                else:
                    st.session_state.flashcards = valid_cards
                    st.session_state.flashcard_answers = {}
                    st.success(f"Created {len(valid_cards)} flashcards.")

    if st.session_state.flashcards:

        st.divider()

        for index, card in enumerate(st.session_state.flashcards):

            with st.expander(
                f"Flashcard {index + 1}: {card['question']}"
            ):

                st.markdown("**Question**")
                st.write(card["question"])

                if st.button(
                    "Reveal Answer",
                    key=f"reveal_{index}"
                ):
                    st.session_state.flashcard_answers[index] = True

                if st.session_state.flashcard_answers.get(index):
                    st.markdown("**Answer**")
                    st.write(card["answer"])


# =====================================================
# MY NOTES / RAG — WEEK 3
# =====================================================

elif page == "My Notes (RAG)":

    st.subheader("🔎 Ask Questions from Your Notes")

    st.markdown(
        '<div class="notes-intro">Upload your TXT or PDF study notes, build a searchable index, '
        'and ask follow-up questions grounded in your own material.</div>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="page-section-label">01 · Your study files</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload additional TXT or PDF notes",
        type=["txt", "pdf"],
        accept_multiple_files=True,
        help=(
            "Maximum 1 MB and 20 PDF pages per file. "
            "PDF text is extracted locally; scanned/image-only PDFs are not supported."
        )
    )

    documents, upload_errors = get_all_documents(uploaded_files or [])

    for error in upload_errors:
        st.warning(error)

    current_signature = calculate_signature(documents)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Available Note Files", len(documents))

    with col2:
        st.metric(
            "Indexed Chunks",
            len(st.session_state.note_index)
            if notes_are_ready(current_signature)
            else 0
        )

    if st.button(
        "🔄 Process Notes and Build Search Index",
        type="primary",
        disabled=not documents
    ):

        try:

            with st.spinner(
                "Chunking notes and preparing embeddings..."
            ):

                new_index = build_index_from_texts(documents)

                st.session_state.note_index = new_index
                st.session_state.index_signature = current_signature

            st.success(
                f"Successfully processed {len(documents)} note files!"
            )

        except Exception as error:
            st.error(
                "Could not process notes. Check your Gemini API key "
                "and available quota."
            )
            st.caption(str(error))

    if notes_are_ready(current_signature):

        st.success("Your notes are ready. You can ask as many questions as you like.")
        st.markdown('<div class="page-section-label">02 · Ask your notes</div>', unsafe_allow_html=True)

        # Display the full notes Q&A conversation on every Streamlit rerun.
        for item in st.session_state.rag_messages:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])
                if item.get("sources"):
                    st.caption("📖 Sources: " + ", ".join(item["sources"]))

        rag_question = st.chat_input(
            "Ask another question from your notes..."
        )

        if rag_question:

            st.session_state.rag_messages.append({
                "role": "user",
                "content": rag_question,
                "sources": []
            })

            if not check_guardrail(rag_question):
                answer = GUARDRAIL_MESSAGE
                sources = []

            else:
                try:
                    with st.spinner("Searching your notes..."):
                        answer, sources = answer_question(
                            rag_question,
                            index=st.session_state.note_index
                        )

                except Exception as error:
                    answer = (
                        "I couldn't answer that from your notes right now. "
                        "Please try again."
                    )
                    sources = []
                    st.error("Could not answer from notes.")
                    st.caption(str(error))

            st.session_state.rag_messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources or []
            })

            st.rerun()

        if st.session_state.rag_messages:
            if st.button("🧹 Clear Notes Chat"):
                st.session_state.rag_messages = []
                st.rerun()

    else:
        st.warning(
            "Process your notes before asking questions. "
            "If you upload or remove files, process them again."
        )

# =====================================================
# EVALUATION DASHBOARD — WEEK 4
# =====================================================

elif page == "Evaluation":

    st.subheader("📊 StudyBuddy Evaluation")
    st.write(
        "Review the evaluation suite and see the latest recorded test results. "
        "Live RAG tests use your configured AI API quota."
    )

    results_path = BASE_DIR / "evaluation_results.json"
    evaluation_data = []

    if EVAL_PATH.exists():
        try:
            with open(EVAL_PATH, "r", encoding="utf-8-sig") as file:
                evaluation_data = json.load(file)
            if not isinstance(evaluation_data, list):
                st.error("eval_questions.json must contain a JSON list.")
                evaluation_data = []
        except (OSError, json.JSONDecodeError) as error:
            st.error(f"Could not read eval_questions.json: {error}")
    else:
        st.warning("eval_questions.json was not found in your project folder.")

    if evaluation_data:
        st.metric("Evaluation questions", len(evaluation_data))
        with st.expander("View evaluation questions and expected keywords"):
            for index, item in enumerate(evaluation_data, start=1):
                if not isinstance(item, dict):
                    continue
                st.markdown(f"**{index}. [{item.get('category', 'General')}] {item.get('question', 'Question')}**")
                keywords = item.get("expected_keywords", [])
                if isinstance(keywords, str):
                    keywords = [keywords]
                st.caption("Expected keywords: " + ", ".join(str(word) for word in keywords))

    st.divider()
    st.markdown("### Latest evaluation results")

    if results_path.exists():
        try:
            with open(results_path, "r", encoding="utf-8-sig") as file:
                report = json.load(file)

            summary = report.get("summary", {})
            run_type = report.get("run_type", "Evaluation")
            passed = int(summary.get("passed", 0))
            failed = int(summary.get("failed", 0))
            total = int(summary.get("total", passed + failed))
            percentage = float(summary.get("pass_percentage", 0))

            st.caption(f"Latest run: {run_type} · {report.get('completed_at', 'Date not recorded')}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Passed", passed)
            c2.metric("Failed", failed)
            c3.metric("Total", total)
            c4.metric("Pass rate", f"{percentage:.1f}%")

            if total and failed == 0:
                st.success("All recorded evaluation tests passed.")
            elif total:
                st.warning("Some evaluation tests failed. Review the details below.")

            for result in report.get("results", []):
                label = "PASS" if result.get("passed") else "FAIL"
                question = result.get("question", "Evaluation question")
                with st.expander(f"{label} · {question}"):
                    st.write(f"Category: {result.get('category', 'N/A')}")
                    st.write(f"Keyword matches: {result.get('keyword_matches', 'N/A')}")
                    st.write(f"Source verified: {result.get('source_verified', 'N/A')}")
                    if result.get("matched_keywords") is not None:
                        st.caption("Matched: " + ", ".join(result.get("matched_keywords", [])))
                    if result.get("error"):
                        st.error(result["error"])
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            st.warning(f"Could not read the saved evaluation report: {error}")
    else:
        st.info(
            "No saved evaluation report yet. Run `python evaluate.py` for local "
            "checks or `python evaluate.py --live` for actual RAG answer tests. "
            "The live command may use your free API quota."
        )

    st.divider()
    st.markdown("### Run evaluation")
    st.code("python evaluate.py\npython evaluate.py --live", language="powershell")
    st.caption(
        "Local checks verify the test configuration and note files without API calls. "
        "Live checks generate answers and may consume API quota."
    )

    st.markdown("### Quality checks")
    st.write("- Answers should be relevant and understandable.")
    st.write("- Notes-based answers should use the supplied notes.")
    st.write("- Unsupported questions should be refused.")
    st.write("- Guardrails should block disallowed requests.")
    st.write("- Automated keyword checks are indicators, not proof of factual correctness.")


# =====================================================
# CONVERSATION HISTORY — WEEK 2
# =====================================================

elif page == "Conversation History":

    st.subheader("🕘 Conversation History")
    st.markdown(
        '<div class="history-intro">Review your previous StudyBuddy questions and answers. '
        'Save the conversation or load it again whenever you need to continue studying.</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.messages:

        st.info("No conversation messages yet.")

    else:

        st.markdown('<div class="page-section-label">Your conversation</div>', unsafe_allow_html=True)
        for index, message in enumerate(st.session_state.messages):

            role = message.get("role", "assistant")

            with st.chat_message(role):

                st.markdown(message.get("content", ""))

                sources = message.get("sources", [])

                if sources:
                    st.caption("Sources: " + ", ".join(sources))

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        if st.button("Save Conversation", use_container_width=True):

            try:
                save_conversation()
                st.success("Conversation saved.")

            except OSError:
                st.error("Could not save conversation.")

    with col2:

        if st.button("Load Conversation", use_container_width=True):

            success, message = load_conversation()

            if success:
                st.success(message)
                st.rerun()

            else:
                st.warning(message)
