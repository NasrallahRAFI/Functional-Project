from __future__ import annotations

import hashlib
import io
import json
import os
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
        "sample_rate": SAMPLE_RATE,
        "feature_shape": [1, N_MELS, TIME_BINS],
        "winner": "D4",
    }, float(artifact["mean"]), float(artifact["std"])


MODEL, MODEL_INFO, FEATURE_MEAN, FEATURE_STD = load_model()


def make_features(audio_bytes: bytes) -> tuple[torch.Tensor, dict[str, object]]:
    if not audio_bytes:
        raise ValueError("The selected WAV file is empty.")
    if len(audio_bytes) < 12 or audio_bytes[:4] not in (b"RIFF", b"RIFX", b"RF64") or audio_bytes[8:12] != b"WAVE":
        raise ValueError("The selected file does not contain a WAV header.")
    audio, source_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("The WAV contains no finite audio samples.")
    mono = np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)
    if source_rate != SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=int(source_rate), target_sr=SAMPLE_RATE)
    if mono.size < 256:
        raise ValueError("The clip is too short to analyze; provide at least 16 ms of audio.")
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
    normalized = (tensor - FEATURE_MEAN) / FEATURE_STD
    return normalized, {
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
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._json(200, {"status": "ready", "model": MODEL_INFO})
            return
        path = unquote(self.path.split("?", 1)[0])
        if path in ("/", "/index.html"):
            target = APP_DIR / "index.html"
        elif path in ("/styles.css", "/app.js"):
            target = APP_DIR / path.lstrip("/")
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

    def log_message(self, fmt: str, *args: object) -> None:
        # Do not log uploaded clip names or user audio content.
        print(f"{self.log_date_time_string()} {self.address_string()} {fmt % args}")


def main() -> None:
    host = os.environ.get("CNN_V60_HOST", "127.0.0.1")
    port = int(os.environ.get("CNN_V60_PORT", "8770"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"CNN V6.0 clip scorer ready at http://{host}:{port}")
    print(f"Run {RUN_ID} | threshold {MODEL_INFO['threshold']:.6f} | audio stays in memory")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping the local scorer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
