"""Tests for the canonical gameplay model registry."""

from __future__ import annotations

from pathlib import Path

import yaml


REGISTRY_PATH = Path(__file__).parents[1] / "model_registry.yaml"


def test_best_model_records_classifier_and_full_video_gate_metrics() -> None:
    """Research selection must preserve both classifier and pipeline-gate evidence."""
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    model = registry["best_model"]
    gate = model["full_video_gameplay_gate"]

    assert model["f1"] > 0
    assert gate["status"] == "pass"
    assert gate["annotated_gameplay_recall"] == 1.0
    assert gate["confirmed_gt_action_recall"] == 1.0
    assert gate["rally_full_coverage_recall"] == 1.0
    assert gate["matched_true_actions_rejected"] == 0
    assert gate["valid_predicted_plays_rejected"] == 0
    assert gate["outside_3s_action_fp_current"] == 114
    assert gate["outside_3s_action_fp_rejected"] == 94
    assert gate["outside_3s_action_fp_remaining"] == 20
    assert gate["outside_3s_action_fp_rejected_fraction"] == 94 / 114
    assert Path(gate["impact_report"]).is_absolute()
    assert Path(gate["validation_result"]).is_absolute()


def test_best_model_records_portable_runtime_assets() -> None:
    """The Qwen integration model has checksum-bound standalone weights."""
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    runtime = registry["best_model"]["runtime"]

    assert runtime["backend"] == "pytorch_qwen"
    assert runtime["onnx_status"] == "not_exported_pytorch_runtime_selected"
    assert runtime["tensorrt_compatible"] is False
    assert runtime["input_shape"] == ["batch", 4, 3, 384, 672]
    assert Path(runtime["weights"]).is_absolute()
    assert len(runtime["weights_sha256"]) == 64
    assert Path(runtime["parity_evidence"]).is_absolute()


def test_beach_domain_model_records_production_selection_and_evidence() -> None:
    """Beach routing resolves the beach rally gate promoted 2026-12-03 (v7 is in history)."""
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    model = registry["domain_models"]["beach"]

    assert model["model_id"] == "rally_beach_sparse_v1_m2_from_prod_v8_epoch3_20261203_r1"
    assert model["status"] == "production"
    assert model["production"] is True
    assert model["production_scope"] == "beach_volleyball"
    assert model["threshold"] == 0.2
    assert model["recipe"] == "config/rally_beach_v1.json"
    assert (REGISTRY_PATH.parent / model["recipe"]).is_file()
    assert model["bundle"] == "googdrive:skyball/checkpoints/gameplay/" + model["model_id"]
    assert len(model["checkpoint_sha256"]) == 64
    history = yaml.safe_load((REGISTRY_PATH.parent / "docs/history/model_registry_history.yaml").read_text(encoding="utf-8"))
    assert history["beach_v7_superseded_20261203"]["model_id"] == "v7_beach_siglip512_prod_finetune_gpu0_20260723"

