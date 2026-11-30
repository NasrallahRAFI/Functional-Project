from __future__ import annotations

import hashlib
import io
import json
import math
import os
import secrets
import threading
import time
import wave
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import librosa
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[2]
RUN_ID = "cnn_v60_run_20261130T082246Z"
DATASET_ID = "cnn-v60-local-source-001"
CHECKPOINT = PROJECT_ROOT / "local" / "study-v6-0" / f"drive-run-{RUN_ID}" / "final_model.pt"
RUN_RECORD = CHECKPOINT.with_name("run_record.json")
CHECKPOINT_SHA256 = "747c9c22d38d69f8220111c15241a21d391b733fcc6c9cf5e5d37e8b5ac0090c"
RUN_RECORD_SHA256 = "31c5031df993ed165a79442abeae8b9683896f007274e950e68a07213f9c79be"
SAMPLE_RATE, N_MELS, N_FFT, HOP, TIME_BINS = 16000, 64, 1024, 256, 128
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
LIVE_WINDOW_SECONDS = 0.496
LIVE_CADENCE_SECONDS = 0.496
QUIET_RMS_DBFS = -80.0
MAX_LIVE_CHUNK_SECONDS = 0.75
SESSIONS: dict[str, dict[str, object]] = {}
SESSION_LOCK = threading.RLock()
RECORDINGS: dict[str, dict[str, object]] = {}
SCORE_LOGS: dict[str, dict[str, object]] = {}
LOCAL_MONITOR_DIR = PROJECT_ROOT / "local" / "study-v6-0" / "monitor-recordings"
TORCH_CPU_THREADS = max(1, int(os.environ.get("CNN_V60_CPU_THREADS", "1")))
torch.set_num_threads(TORCH_CPU_THREADS)
torch.set_num_interop_threads(1)


class D4CheckpointModel(nn.Module):
    """Exact module naming and pooling shape used by the saved D4 checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = (16, 32, 64, 64)
        input_channels = 1
        for output_channels in channels:
            layers.extend(
                [
                    nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
            input_channels = output_channels
        layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.30), nn.Linear(64, 1)])
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model() -> tuple[D4CheckpointModel, dict[str, object], float, float]:
    if not CHECKPOINT.is_file() or not RUN_RECORD.is_file():
        raise FileNotFoundError(
            "The V6 checkpoint is missing. Keep final_model.pt and run_record.json in "
            f"{CHECKPOINT.parent}."
        )
    actual_hash = sha256_file(CHECKPOINT)
    if actual_hash != CHECKPOINT_SHA256:
        raise ValueError(f"V6 checkpoint hash mismatch: {actual_hash}")
    record_hash = sha256_file(RUN_RECORD)
    if record_hash != RUN_RECORD_SHA256:
        raise ValueError(f"V6 run-record hash mismatch: {record_hash}")
    record = json.loads(RUN_RECORD.read_text(encoding="utf-8"))
    if record.get("run_id") != RUN_ID or record.get("dataset_id") != DATASET_ID or record.get("winner") != "D4":
        raise ValueError("The V6 run record does not match the selected checkpoint identity.")
    artifact = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if (artifact.get("config_id") != "D4" or artifact.get("sample_rate") != SAMPLE_RATE
            or artifact.get("n_mels") != N_MELS or artifact.get("time_bins") != TIME_BINS):
        raise ValueError("The V6 checkpoint metadata does not match the D4 inference contract.")
    model = D4CheckpointModel()
    model.load_state_dict(artifact["state_dict"], strict=True)
    model.eval()
    threshold = float(artifact["threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError("The checkpoint threshold is not a probability in (0, 1).")
    return model, {
        "run_id": RUN_ID,
        "dataset_id": DATASET_ID,
        "checkpoint_sha256": actual_hash,
        "threshold": threshold,
        "threshold_logit": math.log(threshold / (1.0 - threshold)),
        "sample_rate": SAMPLE_RATE,
        "feature_shape": [1, N_MELS, TIME_BINS],
        "winner": "D4",
        "window_seconds": LIVE_WINDOW_SECONDS,
        "cadence_seconds": LIVE_CADENCE_SECONDS,
        "quiet_gate_dbfs": QUIET_RMS_DBFS,
        "application_id": "local-drone-detector",
        "protocol_version": 2,
        "model_id": "CNN_V6.0",
        "model_version": "6.0",
        "stage": "FULL",
        "variant": "D4",
        "score_kind": "raw_logit",
        "policy_id": "v6-clip-validation-candidate-v1",
        "threshold_selected": True,
        "frontend_candidate_threshold": math.log(threshold / (1.0 - threshold)),
        "frontend_threshold_status": "CLIP_VALIDATION_THRESHOLD",
        "smoothing_windows": 0,
        "window_samples": round(SAMPLE_RATE * LIVE_WINDOW_SECONDS),
        "validation_eligible": False,
        "experimental_activation": True,
        "test_access": False,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }, float(artifact["mean"]), float(artifact["std"])


MODEL, MODEL_INFO, FEATURE_MEAN, FEATURE_STD = load_model()


def make_features_from_mono(mono: np.ndarray, source_rate: int) -> torch.Tensor:
    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError("Audio contains no finite samples.")
    if source_rate != SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=int(source_rate), target_sr=SAMPLE_RATE)
    if mono.size < 256:
        raise ValueError("The audio window is too short to analyze.")
    mel_power = librosa.feature.melspectrogram(
        y=mono,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP,
        n_mels=N_MELS,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel_power, ref=np.max).astype(np.float32, copy=False)
    tensor = torch.from_numpy(np.ascontiguousarray(log_mel))[None, None]
    tensor = F.interpolate(tensor, size=(N_MELS, TIME_BINS), mode="bilinear", align_corners=False)
    return (tensor - FEATURE_MEAN) / FEATURE_STD


def score_mono(mono: np.ndarray, source_rate: int, channels: int = 1) -> dict[str, object]:
    features = make_features_from_mono(mono, source_rate)
    started = time.perf_counter()
    with torch.inference_mode():
        logit = float(MODEL(features).item())
    elapsed_ms = (time.perf_counter() - started) * 1000
    probability = float(torch.sigmoid(torch.tensor(logit)).item())
    threshold = float(MODEL_INFO["threshold"])
    return {
        "label": "Drone" if probability >= threshold else "Non drone",
        "probability": probability,
        "logit": logit,
        "threshold": threshold,
        "inference_ms": round(elapsed_ms, 1),
        "audio": {
            "sample_rate_hz": int(source_rate),
            "duration_seconds": round(len(mono) / int(source_rate), 3),
            "channels": int(channels),
        },
        "model": MODEL_INFO,
    }


def make_features(audio_bytes: bytes) -> tuple[torch.Tensor, dict[str, object]]:
    if not audio_bytes:
        raise ValueError("The selected WAV file is empty.")
    if len(audio_bytes) < 12 or audio_bytes[:4] not in (b"RIFF", b"RIFX", b"RF64") or audio_bytes[8:12] != b"WAVE":
        raise ValueError("The selected file does not contain a WAV header.")
    audio, source_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("The WAV contains no finite audio samples.")
    mono = np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)
    features = make_features_from_mono(mono, int(source_rate))
    return features, {
        "sample_rate_hz": int(source_rate),
        "duration_seconds": round(len(audio) / int(source_rate), 3),
        "channels": int(audio.shape[1]),
    }


def score_audio(audio_bytes: bytes) -> dict[str, object]:
    features, audio_info = make_features(audio_bytes)
    with torch.inference_mode():
        logit = float(MODEL(features).item())
    probability = float(torch.sigmoid(torch.tensor(logit)).item())
    threshold = float(MODEL_INFO["threshold"])
    return {
        "label": "Drone" if probability >= threshold else "Non drone",
        "probability": probability,
        "logit": logit,
        "threshold": threshold,
        "audio": audio_info,
        "model": MODEL_INFO,
    }


def warm_runtime() -> float:
    """Pay first-use CPU/library setup before the browser starts streaming."""
    started = time.perf_counter()
    browser_rate = 48000
    warm_audio = np.zeros(int(browser_rate * LIVE_WINDOW_SECONDS), dtype=np.float32)
    features = make_features_from_mono(warm_audio, browser_rate)
    with torch.inference_mode():
        MODEL(features)
    return (time.perf_counter() - started) * 1000


WARMUP_MS = warm_runtime()


def read_multipart_audio(content_type: str, body: bytes) -> tuple[str, bytes]:
    envelope = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
    )
    message = BytesParser(policy=policy.default).parsebytes(envelope)
    if not message.is_multipart():
        raise ValueError("Upload must use multipart/form-data.")
    for part in message.iter_parts():
        if part.get_param("name", header="content-disposition") == "audio":
            filename = Path(unquote(part.get_filename() or "clip.wav")).name
            payload = part.get_payload(decode=True) or b""
            if Path(filename).suffix.lower() != ".wav":
                raise ValueError("Choose a WAV audio file.")
            return filename, payload
    raise ValueError("The request did not include an audio file.")


class Handler(BaseHTTPRequestHandler):
    server_version = "CNNV60Local/1.0"

    def _json(self, status: int, payload: dict[str, object]) -> None:
        encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:8770")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._json(200, {"status": "ready", **MODEL_INFO})
            return
        if self.path == "/api/score-log/status":
            session_id = self.headers.get("X-Session-ID", "")
            token = self.headers.get("X-Session-Token", "")
            entry = SCORE_LOGS.get(session_id)
            active = bool(entry and secrets.compare_digest(str(entry["token"]), token))
            self._json(200, {"active": active, "window_records": entry["windows"] if active else 0,
                             "filename": entry["path"].name if active else None})
            return
        path = unquote(self.path.split("?", 1)[0])
        if path in ("/", "/index.html"):
            target = APP_DIR / "index.html"
        elif path in ("/styles.css", "/app.js", "/audio-capture-worklet.js",
                      "/live/styles.css", "/live/app.js", "/live/audio-capture-worklet.js"):
            target = APP_DIR / path.lstrip("/")
            if not target.is_file() and path.startswith("/live/"):
                target = APP_DIR / path.rsplit("/", 1)[-1]
        else:
            self._json(404, {"error": "Page not found."})
            return
        content_type = "text/css; charset=utf-8" if target.suffix == ".css" else (
            "text/javascript; charset=utf-8" if target.suffix == ".js" else "text/html; charset=utf-8"
        )
        payload = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        path = unquote(self.path.split("?", 1)[0])
        if path == "/api/session/start":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4096:
                    raise ValueError("Session request size is invalid.")
                payload = json.loads(self.rfile.read(length))
                session_id = str(payload.get("session_id", ""))
                if not session_id or len(session_id) > 80:
                    raise ValueError("Session ID is invalid.")
                token = secrets.token_urlsafe(24)
                with SESSION_LOCK:
                    SESSIONS[session_id] = {"token": token, "sequence": 0, "sample_rate": None,
                                            "expected_frame": None, "samples": np.empty(0, dtype=np.float32)}
                self._json(200, {"session_id": session_id, "owner_token": token, "model": MODEL_INFO})
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
            return
        if path == "/api/session/stop":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4096:
                    raise ValueError("Session request size is invalid.")
                payload = json.loads(self.rfile.read(length))
                session_id, token = str(payload.get("session_id", "")), str(payload.get("owner_token", ""))
                with SESSION_LOCK:
                    session = SESSIONS.get(session_id)
                    if session is not None and secrets.compare_digest(str(session["token"]), token):
                        SESSIONS.pop(session_id, None)
                self._finish_session_outputs(session_id, token)
                self._json(200, {"status": "stopped"})
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
            return
        if path.startswith("/api/diagnostic-recording/"):
            self._handle_recording(path)
            return
        if path in {"/api/score-log/start", "/api/score-log/stop"}:
            self._handle_score_log(path)
            return
        if path == "/api/audio":
            self._score_live_chunk()
            return
        if self.path != "/api/predict":
            self._json(404, {"error": "Route not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                raise ValueError("WAV files must be smaller than 50 MB.")
            _, raw = read_multipart_audio(self.headers.get("Content-Type", ""), self.rfile.read(length))
            result = score_audio(raw)
            raw = b""
            self._json(200, result)
        except (ValueError, RuntimeError, OSError) as exc:
            self._json(400, {"error": str(exc)})

    def _session_is_owned(self, session_id: str, token: str) -> bool:
        with SESSION_LOCK:
            session = SESSIONS.get(session_id)
            return bool(session and secrets.compare_digest(str(session["token"]), token))

    def _finish_session_outputs(self, session_id: str, token: str) -> None:
        for recording_id, item in list(RECORDINGS.items()):
            if item["session_id"] == session_id and secrets.compare_digest(str(item["token"]), token):
                item["handle"].close()
                RECORDINGS.pop(recording_id, None)
        entry = SCORE_LOGS.get(session_id)
        if entry and secrets.compare_digest(str(entry["token"]), token):
            entry["stream"].write(json.dumps({"record_type": "end", "ended_unix": time.time(),
                                               "reason": "monitor_stopped"}) + "\n")
            entry["stream"].close()
            SCORE_LOGS.pop(session_id, None)

    def _handle_recording(self, path: str) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if path.endswith("/chunk"):
                self._handle_recording_chunk(length)
                return
            if length <= 0 or length > 4096:
                raise ValueError("Recording request size is invalid.")
            payload = json.loads(self.rfile.read(length))
            session_id, token = str(payload.get("session_id", "")), str(payload.get("owner_token", ""))
            if not self._session_is_owned(session_id, token):
                raise ValueError("The microphone session is no longer active.")
            if path.endswith("/start"):
                sample_rate, duration = int(payload.get("sample_rate", 0)), payload.get("duration_seconds")
                if not 8000 <= sample_rate <= 192000 or not isinstance(duration, int) or not 60 <= duration <= 28800:
                    raise ValueError("Recording settings are outside the allowed range.")
                LOCAL_MONITOR_DIR.mkdir(parents=True, exist_ok=True)
                recording_id = secrets.token_hex(12)
                filename = f"cnn_v60_monitor_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{recording_id}.wav"
                handle = wave.open(str(LOCAL_MONITOR_DIR / filename), "wb")
                handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(sample_rate)
                RECORDINGS[recording_id] = {"session_id": session_id, "token": token, "sequence": 0,
                    "sample_rate": sample_rate, "target_frames": sample_rate * duration, "frames": 0,
                    "filename": filename, "handle": handle}
                self._json(200, {"recording_id": recording_id, "filename": filename})
                return
            recording_id = str(payload.get("recording_id", ""))
            item = RECORDINGS.get(recording_id)
            if not item or item["session_id"] != session_id or not secrets.compare_digest(str(item["token"]), token):
                raise ValueError("The recording session is not active.")
            item["handle"].close(); RECORDINGS.pop(recording_id, None)
            self._json(200, {"status": "saved", "filename": item["filename"], "frames": item["frames"]})
        except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
            self._json(400, {"error": str(exc)})

    def _handle_recording_chunk(self, length: int) -> None:
        try:
            sample_rate = int(self.headers.get("X-Sample-Rate", "0"))
            sequence = int(self.headers.get("X-Chunk-Sequence", "-1"))
            recording_id = self.headers.get("X-Recording-ID", "")
            session_id = self.headers.get("X-Session-ID", "")
            token = self.headers.get("X-Session-Token", "")
            if not 8000 <= sample_rate <= 192000 or length <= 0 or length > sample_rate * 60 * 4 or length % 4:
                raise ValueError("Recording chunk size or sample rate is invalid.")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("Recording chunk was truncated.")
            samples = np.frombuffer(body, dtype="<f4")
            item = RECORDINGS.get(recording_id)
            if (not item or item["session_id"] != session_id
                    or not secrets.compare_digest(str(item["token"]), token)
                    or sample_rate != item["sample_rate"] or sequence != item["sequence"]):
                raise ValueError("Recording session or chunk sequence is invalid.")
            if not np.isfinite(samples).all() or item["frames"] + len(samples) > item["target_frames"]:
                raise ValueError("Recording chunk contains invalid samples or exceeds its duration.")
            pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
            item["handle"].writeframesraw(pcm.tobytes())
            item["frames"] += len(samples); item["sequence"] += 1
            self._json(200, {"status": "saved", "frames": item["frames"]})
        except (ValueError, RuntimeError, OSError) as exc:
            self._json(400, {"error": str(exc)})

    def _handle_score_log(self, path: str) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 4096:
                raise ValueError("Score log request size is invalid.")
            payload = json.loads(self.rfile.read(length))
            session_id, token = str(payload.get("session_id", "")), str(payload.get("owner_token", ""))
            if not self._session_is_owned(session_id, token):
                raise ValueError("The microphone session is no longer active.")
            if path.endswith("/start"):
                if payload.get("confirmed_ambient_only") is not True:
                    raise ValueError("Confirm that this is an ambient-only monitoring session.")
                label = str(payload.get("environment_label", "")).strip()
                if len(label) > 120:
                    raise ValueError("Environment label must be 120 characters or fewer.")
                LOCAL_MONITOR_DIR.mkdir(parents=True, exist_ok=True)
                filename = f"cnn_v60_scores_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{secrets.token_hex(8)}.jsonl"
                file_path = LOCAL_MONITOR_DIR / filename
                stream = file_path.open("x", encoding="utf-8")
                stream.write(json.dumps({"record_type": "start", "environment_label": label,
                                         "run_id": RUN_ID, "started_unix": time.time()}) + "\n")
                SCORE_LOGS[session_id] = {"token": token, "path": file_path, "stream": stream,
                                          "windows": 0, "environment_label": label}
                self._json(200, {"status": "logging", "filename": filename})
            else:
                entry = SCORE_LOGS.get(session_id)
                if not entry or not secrets.compare_digest(str(entry["token"]), token):
                    self._json(200, {"status": "not_found"})
                    return
                entry["stream"].write(json.dumps({"record_type": "end", "ended_unix": time.time()}) + "\n")
                entry["stream"].close(); SCORE_LOGS.pop(session_id, None)
                self._json(200, {"status": "saved", "filename": entry["path"].name,
                                 "window_records": entry["windows"]})
        except (ValueError, RuntimeError, json.JSONDecodeError, OSError) as exc:
            self._json(400, {"error": str(exc)})

    def _append_score_log(self, session_id: str, token: str, sequence: int,
                          source_rate: int, source_frame: int | None,
                          result: dict[str, object]) -> None:
        entry = SCORE_LOGS.get(session_id)
        if not entry or not secrets.compare_digest(str(entry["token"]), token):
            return
        record = {"record_type": "window", "sequence": sequence, "source_rate": source_rate,
                  "source_frame": source_frame, "timestamp_unix": time.time(),
                  "status": result.get("status"), "reason": result.get("reason"),
                  "window_rms_dbfs": result.get("window_rms_dbfs"),
                  "raw_score": result.get("raw_score"), "threshold": result.get("threshold"),
                  "probability": result.get("probability"), "drone_candidate": result.get("drone")}
        entry["stream"].write(json.dumps(record, allow_nan=False) + "\n")
        entry["stream"].flush()
        entry["windows"] += 1

    def _score_live_chunk(self) -> None:
        try:
            if self.headers.get_content_type() != "application/octet-stream":
                raise ValueError("Live audio must be sent as float32 samples.")
            source_rate = int(self.headers.get("X-Sample-Rate", "0"))
            length = int(self.headers.get("Content-Length", "0"))
            session_id = self.headers.get("X-Session-ID", "")
            owner_token = self.headers.get("X-Session-Token", "")
            sequence = int(self.headers.get("X-Chunk-Sequence", "-1"))
            source_frame_header = self.headers.get("X-Source-Frame")
            source_frame = int(source_frame_header) if source_frame_header is not None else None
            if not 8000 <= source_rate <= 192000:
                raise ValueError("Unsupported microphone sample rate.")
            if length <= 0 or length > int(source_rate * MAX_LIVE_CHUNK_SECONDS * 4) or length % 4:
                raise ValueError("Live audio chunk size is invalid.")
            if not session_id or sequence < 0:
                raise ValueError("Audio session metadata is invalid.")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("Audio request was truncated.")
            samples = np.frombuffer(body, dtype="<f4").copy()
            if not np.isfinite(samples).all():
                raise ValueError("The microphone supplied non-finite audio samples.")
            with SESSION_LOCK:
                session = SESSIONS.get(session_id)
                if session is None or not secrets.compare_digest(str(session["token"]), owner_token):
                    raise ValueError("The monitor session expired. Stop and start monitoring again.")
                prior_rate = session["sample_rate"]
                expected_frame = session["expected_frame"]
                contiguous = sequence == session["sequence"]
                if source_frame is not None and expected_frame is not None:
                    contiguous = contiguous and source_frame == expected_frame
                if prior_rate not in (None, source_rate):
                    contiguous = False
                if not contiguous:
                    session["samples"] = np.empty(0, dtype=np.float32)
                previous = session["samples"]
                combined = np.concatenate((previous, samples))
                max_samples = int(source_rate * LIVE_WINDOW_SECONDS)
                session["samples"] = combined[-max_samples:]
                session["sample_rate"] = source_rate
                session["sequence"] = sequence + 1
                session["expected_frame"] = (source_frame + len(samples)) if source_frame is not None else None
                window = session["samples"].copy()
            window_seconds = len(window) / source_rate
            if window_seconds < LIVE_WINDOW_SECONDS * 0.98:
                self._json(200, {"status": "warming_up", "window_seconds": round(window_seconds, 3),
                                 "required_seconds": LIVE_WINDOW_SECONDS, "model": MODEL_INFO})
                return
            rms = float(np.sqrt(np.mean(window.astype(np.float64) ** 2))) if window.size else 0.0
            rms_dbfs = 20 * np.log10(max(rms, 1e-15))
            if rms_dbfs < QUIET_RMS_DBFS:
                quiet_result = {"status": "standby", "reason": "quiet",
                                "window_seconds": round(window_seconds, 3),
                                "window_rms_dbfs": round(float(rms_dbfs), 1),
                                "quiet_gate_dbfs": QUIET_RMS_DBFS,
                                "raw_score": None, "threshold": MODEL_INFO["threshold_logit"],
                                "votes": []}
                self._append_score_log(session_id, owner_token, sequence, source_rate, source_frame, quiet_result)
                self._json(200, {**quiet_result, "window_trace": [quiet_result]})
                return
            peak = float(np.max(np.abs(window))) if window.size else 0.0
            result = score_mono(window, source_rate)
            threshold = float(MODEL_INFO["threshold_logit"])
            result.update({"status": "scored", "score": result["logit"],
                           "raw_score": result["logit"], "threshold": threshold,
                           "drone": bool(result["probability"] >= float(MODEL_INFO["threshold"])),
                           "votes": [], "votes_required": 0,
                           "window_seconds": round(window_seconds, 3),
                           "cadence_seconds": LIVE_CADENCE_SECONDS,
                           "peak_dbfs": round(20 * np.log10(max(peak, 1e-7)), 1),
                           "window_rms_dbfs": round(float(rms_dbfs), 1),
                           "quiet_gate_dbfs": QUIET_RMS_DBFS})
            result["window_trace"] = [{key: value for key, value in result.items() if key != "window_trace"}]
            self._append_score_log(session_id, owner_token, sequence, source_rate, source_frame, result)
            self._json(200, result)
        except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:
            self._json(500, {"error": "Live inference failed. Restart the V6.0 local monitor."})

    def log_message(self, fmt: str, *args: object) -> None:
        # Do not log uploaded clip names or user audio content.
        print(f"{self.log_date_time_string()} {self.address_string()} {fmt % args}")


def main() -> None:
    host = os.environ.get("CNN_V60_HOST", "127.0.0.1")
    port = int(os.environ.get("CNN_V60_PORT", "8770"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"CNN V6.0 live monitor ready at http://{host}:{port}")
    print(f"Run {RUN_ID} | {LIVE_WINDOW_SECONDS:.3f}-second window | threshold {MODEL_INFO['threshold']:.6f} | quiet gate {QUIET_RMS_DBFS:.0f} dBFS | warmup {WARMUP_MS:.0f} ms | audio stays in memory")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping the local scorer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
