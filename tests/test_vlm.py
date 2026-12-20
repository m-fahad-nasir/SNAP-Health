import json

import pytest

from snap_health import vlm


class FakeClient:
    """Stands in for ModelClient. Fails once for the images listed in ``fail``."""

    def __init__(self, name, answer, fail=()):
        self.name, self.answer, self.fail, self.calls = name, answer, set(fail), []

    def ask(self, prompt, image=None):
        self.calls.append(image.name)
        if image.name in self.fail:
            self.fail.remove(image.name)
            raise RuntimeError("rate limit")
        return self.answer(image.name)


@pytest.fixture
def plant(tmp_path):
    for level, name in (("Low", "a.jpg"), ("Mid", "b.jpg"), ("High", "c.jpg")):
        (tmp_path / "Plant_A" / level).mkdir(parents=True)
        (tmp_path / "Plant_A" / level / name).write_bytes(b"image")
    return tmp_path / "Plant_A"


def test_gate_parser():
    assert vlm.passed_gate("<Yes>") and vlm.passed_gate("yes.")
    assert not vlm.passed_gate("<No>")


def test_two_stages_and_resume(plant, tmp_path):
    gate = FakeClient("gate", lambda n: "<No>" if n == "a.jpg" else "<Yes>")
    records_a = vlm.run_stage_a(gate, plant, tmp_path / "a.json")
    model = FakeClient("model", lambda n: "Plant Health Status: Healthy", fail=["b.jpg"])
    out = tmp_path / "b.json"
    first = vlm.run_stage_b(model, plant, records_a, "gate", out)
    assert model.calls == ["b.jpg", "c.jpg"]            # the rejected leaf is never sent
    assert "rate limit" in first["b.jpg"]["error"]

    second = vlm.run_stage_b(model, plant, records_a, "gate", out)
    assert model.calls == ["b.jpg", "c.jpg", "b.jpg"]   # only the failed leaf is retried
    assert not any(r["error"] for r in second.values())
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["plant"] == "Plant_A" and len(saved["results"]) == 3


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        vlm.ModelClient("gpt-4.1")


def test_model_config():
    config = vlm.load_models()
    assert set(config["benchmark"]) | {config["stage_a"], config["report"]} <= set(config["models"])
