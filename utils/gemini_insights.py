"""
AI Insights generator using Google Gemini.
Produces language facts, culture notes, and fun info for a detected language.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GOOGLE_API_KEY


def get_language_insights(language: str, iso: str, text_sample: str = "") -> dict:
    """
    Use Gemini to generate rich insights about a detected language.

    Args:
        language: Full language name (e.g., "French").
        iso: ISO 639-1 code (e.g., "fr").
        text_sample: Optional original text snippet for contextual tips.

    Returns:
        {"success": True, "facts": str, "speakers": str, "fun_fact": str, "tip": str}
        or {"success": False, "error": "..."}
    """
    if not GOOGLE_API_KEY:
        return {"success": False, "error": "No API key configured."}

    try:
        import requests
        import json

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={GOOGLE_API_KEY}"

        sample_hint = f'\n\nText sample detected: "{text_sample[:200]}"' if text_sample else ""

        prompt = f"""You are a linguistics expert. The user's text was detected as **{language}** (ISO: {iso}).{sample_hint}

Provide a concise JSON response with exactly these 4 keys:
- "speakers": approximate number of native/total speakers worldwide (1 sentence)
- "fun_fact": one fascinating, surprising linguistic fact about {language} (1-2 sentences)
- "hello": how to say "Hello" in {language} with pronunciation guide
- "tip": one practical tip for learners of {language} (1-2 sentences)

Respond ONLY with valid JSON. No markdown, no extra text."""

        response = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
        response.raise_for_status()

        resp_data = response.json()
        raw = resp_data["candidates"][0]["content"]["parts"][0]["text"].strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        import json
        data = json.loads(raw)
        return {"success": True, **data}

    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code
        if status_code == 429:
            return {"success": False, "error": "Google API quota exceeded for this key. Please check billing."}
        elif status_code == 503:
            return {"success": False, "error": "Google Gemini API is temporarily unavailable (503 Server Error)."}
        else:
            return {"success": False, "error": f"Google API Error: {status_code}"}
    except Exception as e:
        return {"success": False, "error": "Could not connect to Gemini service."}
