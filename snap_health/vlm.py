"""Two-stage VLM analysis (manuscript Section 3.4).

Stage A is a quality gate that runs once per leaf image. Stage B assesses the
images that passed. Outputs are saved after every image, so interrupted runs
resume where they stopped.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from tqdm import tqdm

from .video import LEVELS

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
API_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "google": "GOOGLE_API_KEY"}


def load_models(path: Path = CONFIG_DIR / "models.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_prompt(name: str) -> str:
    return (CONFIG_DIR / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


class ModelClient:
    """One model of configs/models.yaml. ``ask`` sends a prompt with an optional image."""

    def __init__(self, name: str, config: Optional[dict] = None, retries: int = 2, wait: float = 2.0):
        models = (config or load_models())["models"]
        if name not in models:
            raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(models)}")
        self.name = name
        self.cfg = models[name]
        self.retries = retries
        self.wait = wait
        provider = self.cfg["provider"]
        key = os.environ.get(API_KEYS[provider])
        if not key:
            raise RuntimeError(f"{name} needs {API_KEYS[provider]}. Add it to .env (see .env.example).")
        if provider == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=key)
        elif provider == "anthropic":
            from anthropic import Anthropic
            self._client = Anthropic(api_key=key)
        else:
            from google import genai
            self._client = genai.Client(api_key=key)

    def ask(self, prompt: str, image: Optional[Path] = None) -> str:
        for attempt in range(1, self.retries + 1):
            try:
                text = self._request(prompt, image)
                if not text:
                    raise RuntimeError(f"{self.name} returned an empty reply")
                return text.strip()
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(self.wait * attempt)
        raise AssertionError("unreachable")

    def _request(self, prompt: str, image: Optional[Path]) -> Optional[str]:
        provider, model_id = self.cfg["provider"], self.cfg["model_id"]
        max_tokens = self.cfg["max_tokens"]
        # Temperature is only sent when it is set in models.yaml.
        options = {"temperature": self.cfg["temperature"]} if "temperature" in self.cfg else {}
        raw = Path(image).read_bytes() if image else b""
        mime = MIME_TYPES[Path(image).suffix.lower()] if image else ""
        b64 = base64.b64encode(raw).decode("ascii")

        if provider == "openai":
            content = [{"type": "input_text", "text": prompt}]
            if image:
                content.append({"type": "input_image", "image_url": f"data:{mime};base64,{b64}"})
            response = self._client.responses.create(
                model=model_id, input=[{"role": "user", "content": content}],
                max_output_tokens=max_tokens, **options)
            return response.output_text

        if provider == "anthropic":
            content = [{"type": "text", "text": prompt}]
            if image:
                content.insert(0, {"type": "image",
                                   "source": {"type": "base64", "media_type": mime, "data": b64}})
            response = self._client.messages.create(
                model=model_id, max_tokens=max_tokens,
                messages=[{"role": "user", "content": content}], **options)
            return "".join(block.text for block in response.content if block.type == "text")

        from google.genai import types
        parts = [prompt]
        if image:
            parts.append(types.Part.from_bytes(data=raw, mime_type=mime))
        response = self._client.models.generate_content(
            model=model_id, contents=parts,
            config=types.GenerateContentConfig(max_output_tokens=max_tokens, **options))
        return response.text


# =============================================================================
# Pipeline
# =============================================================================
def passed_gate(reply: str) -> bool:
    return re.search(r"\byes\b", reply, flags=re.IGNORECASE) is not None


def list_leaves(plant_dir: Path) -> List[tuple]:
    """(level, image path) of every representative leaf of a plant."""
    return [(level, p) for level in LEVELS for p in sorted((Path(plant_dir) / level).glob("*"))
            if p.suffix.lower() in MIME_TYPES]


def _load(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    return {r["filename"]: r for r in json.loads(path.read_text(encoding="utf-8"))["results"]}


def _save(path: Path, header: dict, records: Dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**header, "results": list(records.values())}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_stage_a(client: ModelClient, plant_dir: Path, out_path: Path) -> Dict[str, dict]:
    """Quality gate. Returns one record per image, keyed by file name."""
    prompt = load_prompt("stage_a_quality")
    records = {k: r for k, r in _load(out_path).items() if not r["error"]}
    header = {"plant": Path(plant_dir).name, "model": client.name}
    for level, path in tqdm(list_leaves(plant_dir), desc=f"Stage A {Path(plant_dir).name}"):
        if path.name in records:
            continue
        record = {"filename": path.name, "level": level, "stage_a_raw": None,
                  "stage_a_passed": False, "stage_a_timestamp": _now(), "error": None}
        try:
            record["stage_a_raw"] = client.ask(prompt, path)
            record["stage_a_passed"] = passed_gate(record["stage_a_raw"])
        except Exception as exc:
            record["error"] = f"stage A: {exc}"
        records[path.name] = record
        _save(out_path, header, records)
    return records


def run_stage_b(client: ModelClient, plant_dir: Path, gate: Dict[str, dict], gate_model: str,
                out_path: Path) -> Dict[str, dict]:
    """Health assessment of the images that passed Stage A."""
    prompt = load_prompt("stage_b_health")
    records = {k: r for k, r in _load(out_path).items() if not r["error"]}
    header = {"plant": Path(plant_dir).name, "model": client.name}
    for level, path in tqdm(list_leaves(plant_dir), desc=f"Stage B {Path(plant_dir).name} {client.name}"):
        if path.name in records:
            continue
        record = {**gate[path.name], "stage_a_model": gate_model, "stage_b_model": client.name,
                  "stage_b_raw": None, "stage_b_timestamp": None}
        if record["stage_a_passed"]:
            try:
                record["stage_b_raw"] = client.ask(prompt, path)
                record["stage_b_timestamp"] = _now()
            except Exception as exc:
                record["error"] = f"stage B: {exc}"
        records[path.name] = record
        _save(out_path, header, records)
    return records
