from __future__ import annotations

import argparse
import base64
import io
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.face_prior import FacePriorHeatmap
from src.models import UNetGenerator
from src.utils import tensor_to_bgr_uint8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local web app for portrait restoration.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/portrait_restoration/checkpoints/best.pt",
        help="Path to generator checkpoint.",
    )
    parser.add_argument("--image_size", type=int, default=128, help="Model input size.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


class PortraitRestorer:
    def __init__(self, checkpoint_path: str | Path, image_size: int = 128) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = int(image_size)
        self.face_prior = FacePriorHeatmap()
        self.model, self.in_channels = self._load_model(Path(checkpoint_path))

    def _load_model(self, checkpoint_path: Path) -> tuple[UNetGenerator, int]:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        if "generator" in ckpt:
            state_dict = ckpt["generator"]
            in_channels = int(ckpt.get("in_channels", state_dict["down1.block.0.weight"].shape[1]))
        else:
            state_dict = ckpt
            in_channels = int(state_dict["down1.block.0.weight"].shape[1])

        model = UNetGenerator(in_channels=in_channels, out_channels=3).to(self.device).eval()
        model.load_state_dict(state_dict)
        return model, in_channels

    @staticmethod
    def _bgr_to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        return x * 2.0 - 1.0

    @staticmethod
    def _to_data_url(image_bgr: np.ndarray) -> str:
        ok, enc = cv2.imencode(".png", image_bgr)
        if not ok:
            raise RuntimeError("Failed to encode image.")
        b64 = base64.b64encode(enc.tobytes()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    def restore(self, image_bgr: np.ndarray) -> dict[str, str | float]:
        orig_h, orig_w = image_bgr.shape[:2]
        resized = cv2.resize(image_bgr, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

        degraded_t = self._bgr_to_tensor(resized).to(self.device)
        if self.in_channels > 3:
            prior = self.face_prior(resized)
            prior_t = torch.from_numpy(prior).float().to(self.device)
            prior_need = self.in_channels - 3
            if prior_need > prior_t.shape[0]:
                raise ValueError(
                    f"Model expects {self.in_channels} channels, but prior has only {prior_t.shape[0]}."
                )
            cond = torch.cat([degraded_t, prior_t[:prior_need]], dim=0).unsqueeze(0)
        else:
            cond = degraded_t[: self.in_channels].unsqueeze(0)

        t0 = time.perf_counter()
        with torch.no_grad():
            pred = self.model(cond)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        restored_small = tensor_to_bgr_uint8(pred)
        restored = cv2.resize(restored_small, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

        return {
            "input": self._to_data_url(image_bgr),
            "restored": self._to_data_url(restored),
            "latency_ms": round(latency_ms, 2),
            "device": str(self.device),
        }


def create_app(restorer: PortraitRestorer) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/restore")
    def api_restore():
        if "file" not in request.files:
            return jsonify({"error": "Missing file field."}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "Empty filename."}), 400
        try:
            raw = file.read()
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
            image_rgb = np.array(pil_img)
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            result = restorer.restore(image_bgr)
            return jsonify(result)
        except Exception as exc:
            return jsonify({"error": f"Inference failed: {exc}"}), 500

    return app


def main() -> None:
    args = parse_args()
    restorer = PortraitRestorer(checkpoint_path=args.checkpoint, image_size=args.image_size)
    app = create_app(restorer)
    print(f"Loaded checkpoint: {Path(args.checkpoint).resolve()}")
    print(f"Model input size: {args.image_size}, channels: {restorer.in_channels}, device: {restorer.device}")
    print(f"Open http://{args.host}:{args.port} in your browser.")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
