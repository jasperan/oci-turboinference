"""The shape of ``profiler/curated_models.yaml``.

``pick_strategy`` indexes the curated entries by key and silently ignores keys it does not know, so a typo or a
tier no hardware can map to only shows up as a wrong or missing config on the one machine that needs it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from profiler.detect import HardwareInfo
from profiler.strategy import _select_hw_tier, pick_strategy

CURATED_YAML = Path(__file__).resolve().parent.parent / "profiler" / "curated_models.yaml"
REQUIRED_KEYS = {"backend", "quant_type", "model_url", "n_gpu_layers", "ctx_size"}
OPTIONAL_KEYS = {"cpu_offload_gb", "estimated_tps"}
BACKENDS = {"vllm", "llamacpp"}


class _UniqueKeyLoader(yaml.SafeLoader):
    """safe_load keeps the last of two equal keys, which would silently drop a model or a tier."""

    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        duplicated = sorted({str(k) for k in keys if keys.count(k) > 1})
        if duplicated:
            raise ValueError(f"duplicate keys in curated_models.yaml: {duplicated}")
        return super().construct_mapping(node, deep=deep)


MODELS = yaml.safe_load(CURATED_YAML.read_text())["models"]
ENTRIES = [(model, tier, cfg) for model, entry in MODELS.items() for tier, cfg in entry["tiers"].items()]

# One machine per hardware tier, as _select_hw_tier names them.
TIER_HARDWARE = {
    "gpu_small": HardwareInfo(True, "NVIDIA T4", 16.0, 64.0, 1000.0, 1),
    "gpu_a10": HardwareInfo(True, "NVIDIA A10", 24.0, 240.0, 1000.0, 1),
    "gpu_64": HardwareInfo(True, "NVIDIA A10", 48.0, 240.0, 1000.0, 2),
    "gpu_96": HardwareInfo(True, "NVIDIA A10", 96.0, 480.0, 1000.0, 4),
    "gpu_192": HardwareInfo(True, "NVIDIA A100", 640.0, 1024.0, 2000.0, 8),
    "cpu_64": HardwareInfo(False, None, 0.0, 64.0, 500.0),
    "cpu_128": HardwareInfo(False, None, 0.0, 128.0, 500.0),
    "cpu_256": HardwareInfo(False, None, 0.0, 256.0, 1000.0),
}


def test_tier_hardware_table_matches_the_tier_selector() -> None:
    assert {tier: _select_hw_tier(hw) for tier, hw in TIER_HARDWARE.items()} == {t: t for t in TIER_HARDWARE}


def test_curated_models_have_no_duplicate_keys() -> None:
    assert yaml.load(CURATED_YAML.read_text(), Loader=_UniqueKeyLoader)["models"] == MODELS


@pytest.mark.parametrize("model", MODELS)
def test_model_declares_its_size(model: str) -> None:
    entry = MODELS[model]
    assert entry["params_b"] > 0
    assert 0 < entry.get("active_params_b", entry["params_b"]) <= entry["params_b"]
    assert entry["tiers"], "a model without tiers can never be picked"


@pytest.mark.parametrize(("model", "tier", "cfg"), ENTRIES, ids=[f"{m}:{t}" for m, t, _ in ENTRIES])
def test_tier_config_is_complete_and_sane(model: str, tier: str, cfg: dict) -> None:
    assert tier in TIER_HARDWARE, f"{tier} is not a tier _select_hw_tier can return, so this entry is never used"
    assert REQUIRED_KEYS <= cfg.keys() <= REQUIRED_KEYS | OPTIONAL_KEYS, sorted(cfg)
    assert cfg["backend"] in BACKENDS
    assert cfg["quant_type"] and cfg["model_url"]
    assert cfg["ctx_size"] > 0 and cfg["n_gpu_layers"] >= -1
    assert cfg.get("cpu_offload_gb", 0) >= 0 and cfg.get("estimated_tps", 1) > 0
    if tier.startswith("cpu_"):
        assert cfg["n_gpu_layers"] == 0 and cfg["backend"] == "llamacpp", "a CPU tier cannot use a GPU or vLLM"
    else:
        assert cfg["n_gpu_layers"] != 0, "a GPU tier that offloads no layers is a CPU config"


@pytest.mark.parametrize(("model", "tier", "cfg"), ENTRIES, ids=[f"{m}:{t}" for m, t, _ in ENTRIES])
def test_pick_strategy_returns_each_entry_for_its_own_id(model: str, tier: str, cfg: dict) -> None:
    """No curated key is shadowed by another model's name matching first."""
    picked = pick_strategy(model, TIER_HARDWARE[tier])
    assert picked.tier == "curated"
    wanted = tuple(cfg[key] for key in ("model_url", "backend", "quant_type", "n_gpu_layers", "ctx_size"))
    assert (picked.model_url, picked.backend, picked.quant_type, picked.n_gpu_layers, picked.ctx_size) == wanted
