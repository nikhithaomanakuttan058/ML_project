from pydub import AudioSegment
import io
import speech_recognition as sr


def recognize_from_file(audio_bytes: bytes, file_extension: str = "wav") -> dict:
    recognizer = sr.Recognizer()

    try:
        # 🔥 Convert ANY audio format → WAV
        audio = AudioSegment.from_file(
            io.BytesIO(audio_bytes),
            format=file_extension
        )
        audio = audio.set_channels(1).set_frame_rate(16000)

        wav_io = io.BytesIO()
        audio.export(wav_io, format="wav")
        wav_io.seek(0)

        # ✅ Now SpeechRecognition can read it
        with sr.AudioFile(wav_io) as source:
            audio_data = recognizer.record(source)

        # Whisper transcription
        text = recognizer.recognize_whisper(audio_data, model="base")

        return {"success": True, "text": text}

    except sr.UnknownValueError:
        return {"success": False, "error": "Could not understand the audio. Please try clearer speech."}
    except sr.RequestError as e:
        return {"success": False, "error": f"Speech recognition service error: {e}"}
    except Exception as e:
        return {"success": False, "error": f"Audio processing error: {e}"}