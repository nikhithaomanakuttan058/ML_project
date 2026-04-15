"""
Language prediction module.
Loads saved model artefacts and provides prediction helpers.
"""
import os
import sys
import re
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH, LANGUAGE_INFO, GOOGLE_API_KEY
from model.preprocessor import clean_text

# Minimum characters a segment must have before we bother predicting
_MIN_SEG_LEN = 5


class LanguagePredictor:
    """Predict the language of a given text."""

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self.label_encoder = joblib.load(LABEL_ENCODER_PATH)

    # ── Single prediction ────────────────────────────────────────────────
    def predict(self, text: str) -> dict:
        """
        Return the predicted language, confidence, and top-3 predictions.

        Returns:
            {
                "language": "English",
                "confidence": 0.97,
                "iso": "en",
                "script": "Latin",
                "region": "Global",
                "top_predictions": [("English", 0.97), ("Dutch", 0.01), ...]
            }
        """
        cleaned = clean_text(text)
        if not cleaned:
            return {
                "language": "Unknown",
                "confidence": 0.0,
                "iso": "",
                "script": "",
                "region": "",
                "top_predictions": [],
                "cleaned_text": "",
            }

        vec = self.vectorizer.transform([cleaned])
        proba = self.model.predict_proba(vec)[0]

        # Top-3
        top_indices = np.argsort(proba)[::-1][:3]
        top_predictions = [
            (self.label_encoder.classes_[i], round(float(proba[i]), 4))
            for i in top_indices
        ]

        lang_name = top_predictions[0][0]
        confidence = top_predictions[0][1]
        info = LANGUAGE_INFO.get(lang_name, {})

        return {
            "language": lang_name,
            "confidence": confidence,
            "iso": info.get("iso", ""),
            "script": info.get("script", ""),
            "region": info.get("region", ""),
            "top_predictions": top_predictions,
            "cleaned_text": cleaned,
        }

    # ── Gemini-powered mixed-language detection ──────────────────────────
    def _gemini_mixed(self, text: str) -> dict | None:
        """
        Use Gemini to segment mixed-language text and identify each segment's
        language. Returns None if Gemini is not available.
        """
        try:
            import requests
            import json

            # gemini-flash-latest is most robust across different API key generations
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={GOOGLE_API_KEY}"

            prompt = f"""You are a multilingual language detection expert.

Analyze the following text and split it into language segments. For each distinct language chunk, return its text and the detected language.

Return ONLY a valid JSON array (no markdown, no commentary) where each element has:
- "text": the text fragment in that language
- "language": the full English name of the language (e.g., "English", "French", "Hindi")
- "confidence": a float 0-1 indicating confidence

Example output format:
[
  {{"text": "Hello world", "language": "English", "confidence": 0.99}},
  {{"text": "Bonjour le monde", "language": "French", "confidence": 0.97}}
]

Text to analyze:
\"\"\"{text}\"\"\""""

            response = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                headers={"Content-Type": "application/json"},
                timeout=15,
            )
            response.raise_for_status()
            
            resp_data = response.json()
            raw = resp_data["candidates"][0]["content"]["parts"][0]["text"].strip()

            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            segments = json.loads(raw)
            if not isinstance(segments, list) or not segments:
                return None

            # Enrich each segment with LANGUAGE_INFO metadata
            enriched = []
            for seg in segments:
                lang = seg.get("language", "Unknown")
                info = LANGUAGE_INFO.get(lang, {})
                enriched.append({
                    "text": seg.get("text", ""),
                    "language": lang,
                    "confidence": float(seg.get("confidence", 0.0)),
                    "iso": info.get("iso", ""),
                    "script": info.get("script", ""),
                    "region": info.get("region", ""),
                })

            langs_found = list({s["language"] for s in enriched if s["language"] != "Unknown"})
            dominant = max(
                langs_found,
                key=lambda l: sum(1 for s in enriched if s["language"] == l),
                default="Unknown",
            )

            return {
                "is_mixed": len(langs_found) > 1,
                "segments": enriched,
                "dominant_language": dominant,
                "languages_found": langs_found,
                "engine": "Gemini",
            }
        except Exception:
            return None

    # ── Mixed-language detection (Gemini → regex fallback) ───────────────
    def predict_mixed(self, text: str) -> dict:
        """
        Detect languages across mixed-language text.

        Strategy:
          1. Try Gemini for intelligent, boundary-aware segmentation.
          2. Fall back to regex sentence splitting + per-sentence ML prediction.

        Returns:
            {
                "is_mixed": bool,
                "segments": [{"text": ..., "language": ..., "confidence": ..., "iso": ..., ...}],
                "dominant_language": str,
                "languages_found": [str, ...],
                "engine": "Gemini" | "ML",
            }
        """
        # ── 1. Gemini path ───────────────────────────────────────────────
        gemini_result = self._gemini_mixed(text)
        if gemini_result is not None:
            return gemini_result

        # ── 2. Fallback: intelligent sub-segmentation + ML prediction ────
        import re
        # Split on sentence/clause boundaries
        raw_segs = re.split(r"[,;.!?\n]+", text)
        segments = []
        
        for r in raw_segs:
            r = r.strip()
            if not r:
                continue
                
            words = r.split()
            # If the segment is long (>4 words), split it into 3-word chunks
            # so we can catch language switches in the middle of a sentence
            if len(words) > 4:
                chunk_size = 3
                chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
                
                merged = []
                for c in chunks:
                    lang = self.predict(c)["language"]
                    if merged and merged[-1]["lang"] == lang:
                        merged[-1]["text"] += " " + c
                    else:
                        merged.append({"text": c, "lang": lang})
                
                for m in merged:
                    segments.append(m["text"])
            else:
                segments.append(r)

        if not segments:
            # Last resort
            segments = [text.strip()] if text.strip() else []

        if not segments:
            return {
                "is_mixed": False,
                "segments": [],
                "dominant_language": "Unknown",
                "languages_found": [],
                "engine": "ML",
            }

        results = []
        for seg in segments:
            pred = self.predict(seg)
            info = LANGUAGE_INFO.get(pred["language"], {})
            results.append({
                "text": seg,
                "language": pred["language"],
                "confidence": pred["confidence"],
                "iso": info.get("iso", ""),
                "script": info.get("script", ""),
                "region": info.get("region", ""),
            })

        langs_found = list({r["language"] for r in results if r["language"] != "Unknown"})
        dominant = max(
            langs_found,
            key=lambda l: sum(1 for r in results if r["language"] == l),
            default="Unknown",
        )

        return {
            "is_mixed": len(langs_found) > 1,
            "segments": results,
            "dominant_language": dominant,
            "languages_found": langs_found,
            "engine": "ML",
        }
