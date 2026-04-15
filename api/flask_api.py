"""
Optional Flask REST API for language detection.

Usage:
    python api/flask_api.py
    
Endpoints:
    POST /api/detect       — {"text": "..."} → language + confidence
    POST /api/detect-audio — multipart audio file → language + confidence
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify
from flask_cors import CORS

from model.predictor import LanguagePredictor
from speech.recognizer import recognize_from_file

app = Flask(__name__)
CORS(app)

predictor = LanguagePredictor()


@app.route("/api/detect", methods=["POST"])
def detect_language():
    """Detect language from text."""
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    result = predictor.predict(data["text"])
    return jsonify(result)


@app.route("/api/detect-audio", methods=["POST"])
def detect_audio():
    """Detect language from uploaded audio file."""
    if "audio" not in request.files:
        return jsonify({"error": "Missing 'audio' file"}), 400

    audio_file = request.files["audio"]
    audio_bytes = audio_file.read()
    ext = os.path.splitext(audio_file.filename)[1].lstrip(".")

    speech_result = recognize_from_file(audio_bytes, ext)
    if not speech_result["success"]:
        return jsonify({"error": speech_result["error"]}), 422

    lang_result = predictor.predict(speech_result["text"])
    lang_result["transcribed_text"] = speech_result["text"]
    return jsonify(lang_result)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
