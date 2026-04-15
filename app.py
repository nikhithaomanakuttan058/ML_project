"""
🌍 AI-Powered Multilingual Language Identification System
Streamlit Dashboard — Text, Audio & File-based language detection.
"""
import streamlit as st
import os
import sys
import datetime
import io

# Ensure project root on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LANGUAGE_INFO, SUPPORTED_TEXT_EXTENSIONS, SUPPORTED_AUDIO_EXTENSIONS, GOOGLE_API_KEY

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="LinguaDetect AI — Language Identifier",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════
if "history" not in st.session_state:
    st.session_state.history = []
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True


def add_to_history(input_type: str, text: str, result: dict):
    """Add a detection result to session history."""
    st.session_state.history.insert(0, {
        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
        "input_type": input_type,
        "text_preview": text[:80] + ("…" if len(text) > 80 else ""),
        "language": result.get("language", "Unknown"),
        "confidence": result.get("confidence", 0),
    })
    # Keep last 50
    st.session_state.history = st.session_state.history[:50]


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ═══════════════════════════════════════════════════════════════════════════════
def inject_css():
    dark = st.session_state.dark_mode
    if dark:
        bg = "linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%)"
        card_bg = "rgba(255,255,255,0.06)"
        card_border = "rgba(255,255,255,0.10)"
        text_color = "#e8e6f0"
        text_muted = "#9d99b3"
        accent = "#7c6aef"
        accent2 = "#38bdf8"
        input_bg = "rgba(255,255,255,0.08)"
        sidebar_bg = "rgba(15,12,41,0.95)"
        success_bg = "rgba(56,189,248,0.12)"
        badge_bg = "rgba(124,106,239,0.18)"
    else:
        bg = "linear-gradient(135deg, #f8f9ff 0%, #e8ecff 50%, #f0f4ff 100%)"
        card_bg = "rgba(255,255,255,0.85)"
        card_border = "rgba(124,106,239,0.15)"
        text_color = "#1e1b4b"
        text_muted = "#6b7280"
        accent = "#6d5ced"
        accent2 = "#0ea5e9"
        input_bg = "rgba(255,255,255,0.9)"
        sidebar_bg = "rgba(248,249,255,0.97)"
        success_bg = "rgba(14,165,233,0.08)"
        badge_bg = "rgba(109,92,237,0.10)"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global ────────────────────────────────────────────── */
    .stApp {{
        background: {bg};
        font-family: 'Inter', sans-serif;
        color: {text_color};
    }}
    .stApp > header {{
        background: transparent;
    }}

    /* ── Sidebar ───────────────────────────────────────────── */
    section[data-testid="stSidebar"] {{
        background: {sidebar_bg};
        backdrop-filter: blur(20px);
        border-right: 1px solid {card_border};
    }}
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li {{
        color: {text_muted};
        font-size: 0.85rem;
    }}

    /* ── Cards ─────────────────────────────────────────────── */
    .glass-card {{
        background: {card_bg};
        backdrop-filter: blur(16px);
        border: 1px solid {card_border};
        border-radius: 16px;
        padding: 1.6rem;
        margin-bottom: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    .glass-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(124,106,239,0.12);
    }}

    /* ── Header ────────────────────────────────────────────── */
    .hero-title {{
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, {accent}, {accent2});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
        letter-spacing: -0.5px;
    }}
    .hero-sub {{
        font-size: 1.05rem;
        color: {text_muted};
        font-weight: 400;
        margin-bottom: 2rem;
    }}

    /* ── Result card ───────────────────────────────────────── */
    .result-card {{
        background: {success_bg};
        border: 1px solid {card_border};
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
    }}
    .lang-badge {{
        display: inline-block;
        background: {badge_bg};
        border: 1px solid {card_border};
        border-radius: 20px;
        padding: 0.35rem 1rem;
        font-size: 0.82rem;
        font-weight: 500;
        color: {accent};
        margin: 0.2rem;
    }}
    .confidence-bar-bg {{
        background: {input_bg};
        border-radius: 10px;
        height: 12px;
        overflow: hidden;
        margin: 0.4rem 0;
    }}
    .confidence-bar-fill {{
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, {accent}, {accent2});
        transition: width 0.6s ease;
    }}
    .stat-label {{
        font-size: 0.78rem;
        color: {text_muted};
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.2rem;
    }}
    .stat-value {{
        font-size: 1.35rem;
        font-weight: 700;
        color: {text_color};
    }}

    /* ── Tabs ──────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: transparent;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px;
        padding: 0.6rem 1.4rem;
        font-weight: 500;
        color: {text_muted};
        background: {card_bg};
        border: 1px solid {card_border};
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, {accent}, {accent2}) !important;
        color: #fff !important;
        border-color: transparent !important;
    }}

    /* ── Buttons ───────────────────────────────────────────── */
    .stButton > button {{
        background: linear-gradient(135deg, {accent}, {accent2});
        color: #fff;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.6rem;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.25s ease;
    }}
    .stButton > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(124,106,239,0.3);
    }}

    /* ── Text area / inputs ────────────────────────────────── */
    .stTextArea textarea, .stTextInput input {{
        background: {input_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 12px !important;
        color: {text_color} !important;
        font-family: 'Inter', sans-serif !important;
        -webkit-text-fill-color: {text_color} !important;
    }}

    /* ── History items ─────────────────────────────────────── */
    .history-item {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.5rem;
        font-size: 0.82rem;
    }}
    .history-item .time {{
        color: {text_muted};
        font-size: 0.72rem;
    }}
    .history-item .lang {{
        font-weight: 600;
        color: {accent};
    }}

    /* ── Misc ──────────────────────────────────────────────── */
    .divider {{
        border-top: 1px solid {card_border};
        margin: 1rem 0;
    }}
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS — HTML renderers
# ═══════════════════════════════════════════════════════════════════════════════

def render_result(result: dict):
    """Render a detection result card."""
    lang = result.get("language", "Unknown")
    conf = result.get("confidence", 0)
    iso = result.get("iso", "")
    script = result.get("script", "")
    region = result.get("region", "")
    top_preds = result.get("top_predictions", [])
    conf_pct = int(conf * 100)

    # Colour gradient based on confidence
    if conf >= 0.8:
        conf_label = "🟢 High"
    elif conf >= 0.5:
        conf_label = "🟡 Medium"
    else:
        conf_label = "🔴 Low"

    st.markdown(f"""
    <div class="result-card">
        <div style="display:flex; flex-wrap:wrap; gap:1.8rem; align-items:flex-start;">
            <div style="flex:1; min-width:180px;">
                <div class="stat-label">Detected Language</div>
                <div class="stat-value">🌐 {lang}</div>
            </div>
            <div style="flex:1; min-width:140px;">
                <div class="stat-label">Confidence {conf_label}</div>
                <div class="stat-value">{conf_pct}%</div>
                <div class="confidence-bar-bg">
                    <div class="confidence-bar-fill" style="width:{conf_pct}%;"></div>
                </div>
            </div>
            <div style="flex:1; min-width:140px;">
                <div class="stat-label">ISO Code</div>
                <div class="stat-value" style="font-size:1.1rem;">{iso}</div>
            </div>
        </div>
        <div class="divider"></div>
        <div style="display:flex; flex-wrap:wrap; gap:1.5rem;">
            <div>
                <div class="stat-label">Script</div>
                <div style="font-weight:500;">{script}</div>
            </div>
            <div>
                <div class="stat-label">Region</div>
                <div style="font-weight:500;">{region}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Top predictions
    if top_preds and len(top_preds) > 1:
        badges = " ".join(
            f'<span class="lang-badge">{name} — {int(score*100)}%</span>'
            for name, score in top_preds
        )
        st.markdown(f"""
        <div style="margin-top:0.4rem;">
            <div class="stat-label">Top Predictions</div>
            {badges}
        </div>
        """, unsafe_allow_html=True)


def render_ai_insights(result: dict, text_sample: str = ""):
    """Render Gemini AI insights below a detection result."""
    if not GOOGLE_API_KEY:
        st.info("💡 Add a GOOGLE_API_KEY to get AI-powered language insights.")
        return

    with st.spinner("🤖 Fetching AI insights from Gemini..."):
        from utils.gemini_insights import get_language_insights
        insights = get_language_insights(
            result.get("language", ""),
            result.get("iso", ""),
            text_sample,
        )

    if not insights["success"]:
        st.warning(f"AI Insights unavailable: {insights.get('error', 'Unknown error')}")
        return

    st.markdown("""
    <div class="glass-card" style="margin-top:0.5rem;">
        <div style="font-size:1rem; font-weight:700; margin-bottom:0.8rem;">✨ AI Language Insights <span style="font-size:0.72rem; opacity:0.6;">powered by Gemini</span></div>
    """, unsafe_allow_html=True)

    cols = st.columns(2)
    with cols[0]:
        st.markdown(f"""<div class="stat-label">🌍 Global Speakers</div>
        <div style="font-size:0.9rem; margin-bottom:0.8rem;">{insights.get('speakers', '—')}</div>""",
        unsafe_allow_html=True)
        st.markdown(f"""<div class="stat-label">👋 Say Hello</div>
        <div style="font-size:0.9rem;">{insights.get('hello', '—')}</div>""",
        unsafe_allow_html=True)
    with cols[1]:
        st.markdown(f"""<div class="stat-label">🤩 Fun Fact</div>
        <div style="font-size:0.9rem; margin-bottom:0.8rem;">{insights.get('fun_fact', '—')}</div>""",
        unsafe_allow_html=True)
        st.markdown(f"""<div class="stat-label">📚 Learner Tip</div>
        <div style="font-size:0.9rem;">{insights.get('tip', '—')}</div>""",
        unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_mixed_result(mixed: dict):
    """Render mixed-language analysis."""
    engine = mixed.get("engine", "ML")
    engine_badge = (
        '<span style="font-size:0.72rem; opacity:0.55; margin-left:0.5rem;">✨ powered by Gemini</span>'
        if engine == "Gemini"
        else '<span style="font-size:0.72rem; opacity:0.55; margin-left:0.5rem;">🤖 ML model</span>'
    )

    if mixed["is_mixed"]:
        st.warning(f"⚡ **Mixed-language input detected!** Languages found: {', '.join(mixed['languages_found'])}")
    else:
        st.info(f"✅ Single language detected: **{mixed['dominant_language']}**")

    if not mixed["segments"]:
        st.caption("No text segments could be extracted.")
        return

    st.markdown(
        f'<div style="font-size:0.78rem; opacity:0.55; margin-bottom:0.5rem;">Segment analysis{engine_badge}</div>',
        unsafe_allow_html=True,
    )

    for seg in mixed["segments"]:
        iso = seg.get("iso", "")
        script = seg.get("script", "")
        region = seg.get("region", "")
        conf_pct = int(seg["confidence"] * 100)
        conf_color = "#4ade80" if conf_pct >= 80 else "#facc15" if conf_pct >= 50 else "#f87171"

        meta_parts = []
        if iso:
            meta_parts.append(f"ISO: <b>{iso}</b>")
        if script:
            meta_parts.append(f"Script: <b>{script}</b>")
        if region:
            meta_parts.append(f"Region: <b>{region}</b>")
        meta_html = " &nbsp;·&nbsp; ".join(meta_parts)

        st.markdown(f"""
        <div class="glass-card" style="padding:0.9rem 1.1rem; margin-bottom:0.5rem;">
            <div style="display:flex; align-items:center; gap:0.7rem; flex-wrap:wrap; margin-bottom:0.45rem;">
                <span class="lang-badge">{seg['language']}</span>
                <span style="font-size:0.82rem; font-weight:600; color:{conf_color};">{conf_pct}% confidence</span>
            </div>
            <div style="font-size:0.9rem; margin-bottom:0.35rem; opacity:0.9;">"{seg['text'][:200]}"</div>
            <div style="font-size:0.75rem; opacity:0.5;">{meta_html}</div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_predictor():
    from model.predictor import LanguagePredictor
    return LanguagePredictor()


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="hero-title" style="font-size:1.4rem;">🌍 LinguaDetect AI</div>', unsafe_allow_html=True)
        st.markdown("---")

        # Dark/Light toggle
        st.session_state.dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)

        st.markdown("---")
        st.markdown("### 📊 Detection History")

        if not st.session_state.history:
            st.caption("No detections yet. Try detecting a language!")
        else:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.history = []
                st.rerun()

            for item in st.session_state.history[:15]:
                icon = {"Text": "📝", "Audio": "🎤", "File": "📄"}.get(item["input_type"], "🔍")
                st.markdown(f"""
                <div class="history-item">
                    <div class="time">{item['timestamp']} · {icon} {item['input_type']}</div>
                    <div class="lang">{item['language']} <span style="opacity:0.6;">({int(item['confidence']*100)}%)</span></div>
                    <div style="opacity:0.7; font-size:0.76rem; margin-top:2px;">{item['text_preview']}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🌐 Supported Languages")
        lang_list = ", ".join(sorted(LANGUAGE_INFO.keys()))
        st.caption(lang_list)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ═══════════════════════════════════════════════════════════════════════════════

def tab_text(predictor):
    """Text input tab."""
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### ✍️ Enter text to detect its language")

    text_input = st.text_area(
        "Type or paste text here",
        height=150,
        placeholder="e.g. Bonjour le monde! / नमस्ते दुनिया / مرحبا بالعالم",
        label_visibility="collapsed",
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        detect_btn = st.button("🔍 Detect Language", use_container_width=True, key="detect_text")
    with col2:
        mixed_btn = st.button("🔀 Mixed Detection", use_container_width=True, key="detect_mixed")
    with col3:
        translate_btn = st.button("🌐 Detect & Translate", use_container_width=True, key="detect_translate")

    st.markdown('</div>', unsafe_allow_html=True)

    if detect_btn and text_input.strip():
        with st.spinner("Detecting language..."):
            result = predictor.predict(text_input)
        render_result(result)
        add_to_history("Text", text_input, result)
        if result.get("language", "Unknown") != "Unknown":
            render_ai_insights(result, text_input)

    if mixed_btn and text_input.strip():
        with st.spinner("Analysing text segments..."):
            mixed = predictor.predict_mixed(text_input)
        render_mixed_result(mixed)
        add_to_history("Text", text_input, {
            "language": mixed["dominant_language"],
            "confidence": max((s["confidence"] for s in mixed["segments"]), default=0),
        })

    if translate_btn and text_input.strip():
        with st.spinner("Detecting & translating..."):
            result = predictor.predict(text_input)
        render_result(result)
        add_to_history("Text", text_input, result)

        if result["language"] != "Unknown" and result["iso"] != "en":
            with st.spinner("Translating to English via Gemini..."):
                from utils.translator import translate_to_english
                tr = translate_to_english(text_input, result["iso"])
            if tr["success"]:
                engine = tr.get("engine", "")
                engine_label = f' <span style="opacity:0.5; font-size:0.72rem;">via {engine}</span>' if engine else ""
                st.markdown(f"""
                <div class="glass-card">
                    <div class="stat-label">🌐 English Translation{engine_label}</div>
                    <div style="font-size:1rem; margin-top:0.4rem;">{tr['translated']}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error(f"Translation failed: {tr['error']}")
        elif result["iso"] == "en":
            st.info("Text is already in English — no translation needed.")

        if result.get("language", "Unknown") != "Unknown":
            render_ai_insights(result, text_input)

    if (detect_btn or mixed_btn or translate_btn) and not text_input.strip():
        st.warning("Please enter some text first.")


def tab_audio(predictor):
    """Audio input tab."""
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 🎤 Audio Language Detection")
    st.caption("Record via microphone or upload an audio file (.wav, .mp3, .flac)")

    audio_source = st.radio(
        "Audio source",
        ["🎙️ Record from Microphone", "📁 Upload Audio File"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if audio_source == "🎙️ Record from Microphone":
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        try:
            from audio_recorder_streamlit import audio_recorder
            audio_bytes = audio_recorder(
                text="Click to record",
                recording_color="#7c6aef",
                neutral_color="#6b7280",
                icon_size="2x",
                pause_threshold=3.0,
            )
            if audio_bytes:
                st.audio(audio_bytes, format="audio/wav")
                if st.button("🔍 Detect from Recording", key="detect_mic"):
                    with st.spinner("Converting speech to text..."):
                        from speech.recognizer import recognize_from_file
                        speech_result = recognize_from_file(audio_bytes, "wav")
                    if speech_result["success"]:
                        st.success(f"📝 Transcribed: *{speech_result['text']}*")
                        with st.spinner("Detecting language..."):
                            result = predictor.predict(speech_result["text"])
                        render_result(result)
                        add_to_history("Audio", speech_result["text"], result)
                    else:
                        st.error(speech_result["error"])
        except ImportError:
            st.info("Microphone recording requires `audio-recorder-streamlit`. It appears to not be available. Please use file upload instead.")
        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        uploaded_audio = st.file_uploader(
            "Upload audio file",
            type=["wav", "mp3", "flac", "m4a", "ogg"],
            key="audio_upload",
        )
        if uploaded_audio:
            st.audio(uploaded_audio)
            if st.button("🔍 Detect from Audio", key="detect_audio_file"):
                with st.spinner("Converting speech to text..."):
                    from speech.recognizer import recognize_from_file
                    audio_bytes = uploaded_audio.read()
                    ext = os.path.splitext(uploaded_audio.name)[1].lstrip(".")
                    speech_result = recognize_from_file(audio_bytes, ext)
                if speech_result["success"]:
                    st.success(f"📝 Transcribed: *{speech_result['text']}*")
                    with st.spinner("Detecting language..."):
                        result = predictor.predict(speech_result["text"])
                    render_result(result)
                    add_to_history("Audio", speech_result["text"], result)
                else:
                    st.error(speech_result["error"])
        st.markdown('</div>', unsafe_allow_html=True)


def tab_file(predictor):
    """File upload tab."""
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 📄 Detect Language from File")
    st.caption("Upload a .txt or .pdf file and detect the language of its contents.")

    uploaded_file = st.file_uploader(
        "Upload a text file",
        type=["txt", "pdf"],
        key="file_upload",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file:
        with st.spinner("Reading file..."):
            ext = os.path.splitext(uploaded_file.name)[1].lower()
            if ext == ".txt":
                from utils.file_reader import read_txt
                file_text = read_txt(uploaded_file)
            elif ext == ".pdf":
                from utils.file_reader import read_pdf
                file_text = read_pdf(uploaded_file)
            else:
                file_text = ""
                st.error("Unsupported file type.")

        if file_text and not file_text.startswith("[Error"):
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("**📜 Extracted Text** (preview):")
            st.text(file_text[:500] + ("…" if len(file_text) > 500 else ""))
            st.markdown('</div>', unsafe_allow_html=True)

            if st.button("🔍 Detect Language from File", key="detect_file"):
                with st.spinner("Detecting language..."):
                    result = predictor.predict(file_text)
                render_result(result)
                add_to_history("File", file_text, result)
                if result.get("language", "Unknown") != "Unknown":
                    render_ai_insights(result, file_text[:200])

                # Optional translation
                if result["language"] != "Unknown" and result["iso"] != "en":
                    if st.button("🌐 Translate to English", key="translate_file"):
                        with st.spinner("Translating..."):
                            from utils.translator import translate_to_english
                            tr = translate_to_english(file_text[:2000], result["iso"])
                        if tr["success"]:
                            st.markdown(f"""
                            <div class="glass-card">
                                <div class="stat-label">🌐 English Translation (first 2000 chars)</div>
                                <div style="font-size:0.95rem; margin-top:0.4rem;">{tr['translated']}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.error(tr["error"])
        elif file_text:
            st.error(file_text)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    inject_css()
    render_sidebar()

    # Header
    st.markdown("""
    <div style="text-align:center; padding:1rem 0 0.5rem;">
        <div class="hero-title">🌍 LinguaDetect AI</div>
        <div class="hero-sub">Intelligent multilingual language identification — text, audio &amp; files</div>
    </div>
    """, unsafe_allow_html=True)

    # Load model
    try:
        predictor = load_predictor()
    except Exception as e:
        st.error(f"⚠️ Model not found. Please train the model first by running:\n\n```bash\npython model/train.py\n```\n\nError: {e}")
        return

    # Tabs
    tab1, tab2, tab3 = st.tabs(["✍️ Text Input", "🎤 Audio Input", "📄 File Upload"])

    with tab1:
        tab_text(predictor)
    with tab2:
        tab_audio(predictor)
    with tab3:
        tab_file(predictor)

    # Footer
    st.markdown("---")
    api_status = "🟢 Gemini API Connected" if GOOGLE_API_KEY else "🔴 Gemini API not configured"
    st.markdown(f"""
    <div style="text-align:center; opacity:0.5; font-size:0.78rem; padding-bottom:1rem;">
        Built with ❤️ using Streamlit · Scikit-learn · SpeechRecognition · Google Gemini &nbsp;|&nbsp; {api_status}
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
