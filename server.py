"""HTTP server for the Emergency Voice & Tone Triage web application.

Serves the static frontend and exposes:
  - GET  /api/health
  - POST /api/analyze  (local acoustic+semantic triage, with optional Gemini multimodal audio)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any
import urllib.error
import urllib.request

try:
    import edge_tts
except ImportError:  # pragma: no cover - optional dependency
    edge_tts = None

from triage_engine import (
    analyze_emergency,
    analyze_words,
    build_natural_speech_segments,
)

NEURAL_VOICES = [
    {"id": "en-US-AvaMultilingualNeural", "label": "Ava — Warm & Natural (US Female)"},
    {"id": "en-US-AndrewMultilingualNeural", "label": "Andrew — Calm & Reassuring (US Male)"},
    {"id": "en-US-AriaNeural", "label": "Aria — Clear & Empathetic (US Female)"},
    {"id": "en-US-BrianNeural", "label": "Brian — Steady & Grounded (US Male)"},
    {"id": "en-GB-SoniaNeural", "label": "Sonia — Natural & Composed (UK Female)"},
    {"id": "en-IN-NeerjaNeural", "label": "Neerja — Natural & Warm (India Female)"},
    {"id": "en-IN-PrabhatNeural", "label": "Prabhat — Calm & Clear (India Male)"},
]
DEFAULT_NEURAL_VOICE = NEURAL_VOICES[0]["id"]
ALLOWED_NEURAL_VOICE_IDS = {v["id"] for v in NEURAL_VOICES}

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_BODY_BYTES = 25 * 1024 * 1024  # 25 MB limit for 16kHz WAV / audio payloads
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
WISPR_API_URL = os.environ.get(
    "WISPR_FLOW_API_URL", "https://platform-api.wisprflow.ai/api/v1/dash/api"
)
EMERGENCY_DICTIONARY = [
    "CPR",
    "AED",
    "EpiPen",
    "Narcan",
    "naloxone",
    "Heimlich",
    "anaphylaxis",
    "tourniquet",
    "angina",
    "seizure",
    "stroke",
    "hyperventilating",
]

GEMINI_TRIAGE_PROMPT = """You are an emergency triage voice assistant.
Analyze BOTH the caller's spoken words AND their vocal tone/emotion/urgency cues (if audio is attached, listen closely to breathing, panic, trembling, shouting, background alarms/fire/crash sounds, and speech pace).
Also consider the provided client-side acoustic telemetry and transcript.

Return ONLY valid JSON matching this exact schema (no markdown fences):
{
  "transcript": "accurate transcript of what the caller said (use provided transcript if no audio)",
  "urgencyLevel": "CRITICAL" | "HIGH" | "MODERATE" | "LOW",
  "urgencyBadge": "short 3-5 word urgency summary",
  "urgencyScore": 0-100 integer,
  "semanticScore": 0-100 integer,
  "detectedToneLabel": "short vocal tone label e.g. Panicked / High Vocal Distress",
  "detectedToneSummary": "1-2 sentence explanation of the caller's vocal tone and urgency",
  "category": {
    "id": "snake_case_id",
    "title": "Clear emergency category title"
  },
  "callRecommendation": "SHORT ALL-CAPS CALL TO ACTION",
  "emergencyNumbers": ["112", "911"],
  "toneAdaptiveOpening": "1 calm or direct opening sentence matched to their emotional state",
  "steps": ["step 1", "step 2", "step 3"],
  "doNotDo": ["critical warning 1", "critical warning 2"],
  "ttsRate": 0.90 to 1.05 float (slower ~0.90 if panicked, ~1.0 if calm),
  "ttsPitch": 0.95 to 1.02 float,
  "ttsStyle": "short description of speaking style"
}
Keep steps concise, medically sound, safety-first, and immediately actionable."""


def _call_gemini_multimodal(
    api_key: str,
    model: str,
    transcript: str,
    acoustic_metrics: dict[str, Any],
    audio_base64: str | None,
    audio_mime_type: str | None,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    """Send audio + acoustic context to Gemini REST API and normalize into triage response."""
    parts: list[dict[str, Any]] = [{"text": GEMINI_TRIAGE_PROMPT}]

    if audio_base64 and audio_mime_type:
        parts.append(
            {
                "inlineData": {
                    "mimeType": audio_mime_type,
                    "data": audio_base64,
                }
            }
        )

    context_payload = {
        "transcript": transcript,
        "acousticMetrics": acoustic_metrics,
    }
    parts.append({"text": f"Caller context JSON:\n{json.dumps(context_payload)}"})

    body = json.dumps(
        {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=25) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    candidates = raw.get("candidates") or []
    if not candidates:
        raise ValueError("No candidates returned by Gemini API")

    text_out = candidates[0]["content"]["parts"][0]["text"]
    parsed = json.loads(text_out)

    steps = parsed.get("steps") or baseline["steps"]
    do_not_do = parsed.get("doNotDo") or baseline["doNotDo"]
    tone_opening = (parsed.get("toneAdaptiveOpening") or baseline["toneAdaptiveOpening"]).strip()
    urgency_level = parsed.get("urgencyLevel") or baseline["urgencyLevel"]
    cat = parsed.get("category") or baseline["category"]
    category_title = cat.get("title") or baseline["category"]["title"]

    spoken_parts = [tone_opening, f"Assessment: {category_title}. Urgency level: {urgency_level}."]
    for idx, step in enumerate(steps, start=1):
        spoken_parts.append(f"Step {idx}: {step}")
    if do_not_do:
        spoken_parts.append("Important safety warning: " + " ".join(do_not_do))

    acoustics = dict(baseline["acoustic"])
    if parsed.get("detectedToneLabel"):
        acoustics["toneLabel"] = parsed["detectedToneLabel"]
    if parsed.get("detectedToneSummary"):
        acoustics["toneSummary"] = parsed["detectedToneSummary"]

    final_transcript = parsed.get("transcript") or baseline["transcript"]
    word_analysis, word_summary = analyze_words(final_transcript)
    segments = build_natural_speech_segments(
        tone_cat=acoustics.get("toneCategory", "neutral"),
        category_title=category_title,
        urgency_level=urgency_level,
        tone_opening=tone_opening,
        steps=steps,
        do_not_do=do_not_do,
    )

    return {
        "engine": f"gemini-multimodal ({model})",
        "transcript": final_transcript,
        "wordAnalysis": word_analysis,
        "wordSummary": word_summary,
        "urgencyLevel": urgency_level,
        "urgencyBadge": parsed.get("urgencyBadge") or baseline["urgencyBadge"],
        "urgencyScore": int(parsed.get("urgencyScore", baseline["urgencyScore"])),
        "semanticScore": int(parsed.get("semanticScore", baseline["semanticScore"])),
        "acoustic": acoustics,
        "category": {
            "id": cat.get("id") or baseline["category"]["id"],
            "title": category_title,
        },
        "callRecommendation": parsed.get("callRecommendation") or baseline["callRecommendation"],
        "emergencyNumbers": parsed.get("emergencyNumbers") or baseline["emergencyNumbers"],
        "summary": (
            f"{tone_opening} {category_title} ({urgency_level}, "
            f"score {int(parsed.get('urgencyScore', baseline['urgencyScore']))}/100). "
            f"Detected tone: {acoustics['toneLabel']}."
        ),
        "toneAdaptiveOpening": tone_opening,
        "steps": steps,
        "doNotDo": do_not_do,
        "audioOutput": {
            "script": " ".join(seg["text"] for seg in segments),
            "segments": segments,
            "tts": {
                "rate": float(parsed.get("ttsRate", baseline["audioOutput"]["tts"]["rate"])),
                "pitch": float(parsed.get("ttsPitch", baseline["audioOutput"]["tts"]["pitch"])),
                "style": parsed.get("ttsStyle") or baseline["audioOutput"]["tts"]["style"],
            },
        },
        "disclaimer": baseline["disclaimer"],
    }


def _call_wispr_flow_api(
    api_key: str,
    wav_base64: str,
    existing_text: str = "",
) -> str:
    """Transcribe 16 kHz mono 16-bit PCM WAV audio via the Wispr Flow REST API."""
    payload = {
        "audio": wav_base64,
        "language": ["en"],
        "context": {
            "app": {"name": "PulseVoice Triage", "type": "ai"},
            "dictionary_context": EMERGENCY_DICTIONARY,
            "textbox_contents": {
                "before_text": existing_text[:300],
                "selected_text": "",
                "after_text": "",
            },
        },
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        WISPR_API_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    # Wispr Flow REST returns {"text": "..."} (or status/asr_text depending on version)
    transcript = str(data.get("text") or data.get("asr_text") or "").strip()
    if not transcript:
        raise ValueError("Wispr Flow returned empty transcript")
    return transcript


def _transcribe_wav_windows_sapi(wav_base64: str) -> str:
    """Fallback local Windows speech recognition on 16kHz PCM WAV audio."""
    if os.name != "nt" or not wav_base64:
        return ""

    wav_bytes = base64.b64decode(wav_base64)
    if len(wav_bytes) < 100:
        return ""

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_path = tmp.name

        escaped_path = tmp_path.replace("'", "''")
        ps_script = (
            "Add-Type -AssemblyName System.Speech\n"
            "$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine("
            "[System.Globalization.CultureInfo]::new('en-US'))\n"
            "$rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))\n"
            f"$rec.SetInputToWaveFile('{escaped_path}')\n"
            "$out = @()\n"
            "while ($true) {\n"
            "  try { $res = $rec.Recognize() } catch { break }\n"
            "  if ($null -eq $res) { break }\n"
            "  if ($res.Text) { $out += $res.Text }\n"
            "}\n"
            "$rec.Dispose()\n"
            "Write-Output ($out -join ' ')\n"
        )
        encoded_cmd = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded_cmd],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            return ""
        return completed.stdout.strip()
    except Exception:
        return ""
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _synthesize_neural_tts(text: str, voice: str, rate_float: float = 1.0) -> bytes:
    """Generate natural neural MP3 speech bytes via edge-tts."""
    if edge_tts is None:
        raise RuntimeError("edge-tts is not installed")
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Empty text for TTS")

    selected_voice = voice if voice in ALLOWED_NEURAL_VOICE_IDS else DEFAULT_NEURAL_VOICE
    delta_pct = round((max(0.75, min(1.3, rate_float)) - 1.0) * 100)
    rate_str = f"{delta_pct:+d}%"

    async def _run() -> bytes:
        comm = edge_tts.Communicate(text=clean_text, voice=selected_voice, rate=rate_str)
        chunks: list[bytes] = []
        async for msg in comm.stream():
            if msg.get("type") == "audio":
                chunks.append(msg["data"])
        return b"".join(chunks)

    audio_bytes = asyncio.run(_run())
    if not audio_bytes:
        raise RuntimeError("No audio synthesized by edge-tts")
    return audio_bytes


class TriageHTTPHandler(SimpleHTTPRequestHandler):
    """Serves static frontend assets and JSON API endpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep server logs clean and concise
        super().log_message(format, *args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return

        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "geminiConfigured": bool(os.environ.get("GEMINI_API_KEY")),
                    "wisprConfigured": bool(os.environ.get("WISPR_FLOW_API_KEY")),
                    "neuralTtsAvailable": edge_tts is not None,
                    "neuralVoices": NEURAL_VOICES,
                    "defaultNeuralVoice": DEFAULT_NEURAL_VOICE,
                    "localSttAvailable": os.name == "nt",
                    "defaultModel": DEFAULT_GEMINI_MODEL,
                },
            )
            return

        if self.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        route = self.path.split("?")[0]
        if route not in ("/api/analyze", "/api/analyze-words", "/api/tts"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return

        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                if content_length > MAX_BODY_BYTES
                else HTTPStatus.BAD_REQUEST,
                {"error": "Request payload empty or exceeds 25 MB limit"},
            )
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON payload"})
            return

        if route == "/api/tts":
            try:
                mp3 = _synthesize_neural_tts(
                    text=str(payload.get("text") or ""),
                    voice=str(payload.get("voice") or DEFAULT_NEURAL_VOICE),
                    rate_float=float(payload.get("rate") or 1.0),
                )
                self._send_bytes(HTTPStatus.OK, "audio/mpeg", mp3)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return

        transcript = str(payload.get("transcript") or "")
        if route == "/api/analyze-words":
            word_analysis, word_summary = analyze_words(transcript)
            self._send_json(
                HTTPStatus.OK,
                {"wordAnalysis": word_analysis, "wordSummary": word_summary},
            )
            return

        acoustic_metrics = payload.get("acousticMetrics") or {}
        use_gemini = bool(payload.get("useGemini", True))
        use_wispr = bool(payload.get("useWisprFlow", True))
        api_key = str(payload.get("geminiApiKey") or os.environ.get("GEMINI_API_KEY") or "").strip()
        wispr_key = str(payload.get("wisprApiKey") or os.environ.get("WISPR_FLOW_API_KEY") or "").strip()
        model = str(payload.get("geminiModel") or DEFAULT_GEMINI_MODEL).strip()
        audio_base64 = payload.get("audioBase64")
        audio_mime_type = payload.get("audioMimeType")
        wav_base64 = payload.get("wavBase64")

        transcription_provider = "browser-speech"
        wispr_note = None

        if use_wispr and wispr_key and wav_base64:
            try:
                transcript = _call_wispr_flow_api(
                    api_key=wispr_key,
                    wav_base64=str(wav_base64),
                    existing_text=transcript,
                )
                transcription_provider = "wispr-flow-api"
            except (urllib.error.URLError, urllib.error.HTTPError, ValueError, KeyError, json.JSONDecodeError) as exc:
                wispr_note = f"Wispr Flow API unavailable ({exc}); used fallback speech recognition."

        # If browser SpeechRecognition returned empty, fall back to local Windows Speech Recognition on 16kHz WAV
        if not transcript.strip() and wav_base64:
            local_text = _transcribe_wav_windows_sapi(str(wav_base64))
            if local_text:
                transcript = local_text
                transcription_provider = "windows-local-stt"

        baseline = analyze_emergency(transcript=transcript, acoustic_metrics=acoustic_metrics)
        baseline["transcriptionProvider"] = transcription_provider
        if wispr_note:
            baseline["wisprNote"] = wispr_note

        if use_gemini and api_key and (audio_base64 or transcript.strip()):
            try:
                gemini_result = _call_gemini_multimodal(
                    api_key=api_key,
                    model=model,
                    transcript=transcript,
                    acoustic_metrics=acoustic_metrics,
                    audio_base64=audio_base64,
                    audio_mime_type=audio_mime_type,
                    baseline=baseline,
                )
                gemini_result["transcriptionProvider"] = transcription_provider
                if wispr_note:
                    gemini_result["wisprNote"] = wispr_note
                self._send_json(HTTPStatus.OK, gemini_result)
                return
            except (urllib.error.URLError, urllib.error.HTTPError, ValueError, KeyError, json.JSONDecodeError) as exc:
                baseline["fallbackReason"] = f"Gemini API unavailable ({exc}); used local acoustic+semantic engine."

        self._send_json(HTTPStatus.OK, baseline)


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    """Start the threaded HTTP server."""
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    server = ThreadingHTTPServer((host, port), TriageHTTPHandler)
    print(f"Emergency Voice Triage server running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Emergency Voice & Tone Triage server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")), help="Port (default: 8080)")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)
