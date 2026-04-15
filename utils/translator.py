"""
Translation helper using Google Gemini API.
Falls back to deep_translator (googletrans) if Gemini is unavailable.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GOOGLE_API_KEY


def translate_to_english(text: str, src_lang_iso: str = "auto") -> dict:
    """
    Translate text to English using Google Gemini API.

    Args:
        text: Input text in any language.
        src_lang_iso: ISO 639-1 code of source language, or 'auto'.

    Returns:
        {"success": True, "translated": "...", "src": "xx"}
        or {"success": False, "error": "..."}
    """
    # Try Gemini first
    if GOOGLE_API_KEY:
        try:
            import requests

            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={GOOGLE_API_KEY}"

            lang_hint = f"(source language ISO code: {src_lang_iso})" if src_lang_iso != "auto" else ""
            prompt = (
                f"Translate the following text to English {lang_hint}. "
                f"Return ONLY the translated text, no explanation, no quotes:\n\n{text}"
            )
            response = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                headers={"Content-Type": "application/json"},
                timeout=10,
            )
            response.raise_for_status()
            
            resp_data = response.json()
            translated = resp_data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return {
                "success": True,
                "translated": translated,
                "src": src_lang_iso,
                "engine": "Gemini",
            }
        except Exception as e:
            # Fall through to backup
            pass

    # Fallback: deep_translator
    try:
        from deep_translator import GoogleTranslator
        source_lang = "auto" if src_lang_iso == "auto" else src_lang_iso
        translator = GoogleTranslator(source=source_lang, target="en")
        translated_text = translator.translate(text)
        return {
            "success": True,
            "translated": translated_text,
            "src": source_lang,
            "engine": "GoogleTranslate",
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Translation failed: {e}",
        }
