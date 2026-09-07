from pathlib import Path

import scripts.evaluate_ablation as evaluate_ablation
import scripts.evaluate_ablation_physical as evaluate_ablation_physical


def test_latest_run_can_search_a_custom_ablation_root(tmp_path):
    older = tmp_path / "final_full_20260906_010000"
    newer = tmp_path / "final_full_20260906_020000"
    older.mkdir()
    newer.mkdir()
    (older / "best_model.pth").touch()
    (newer / "best_model.pth").touch()

    assert evaluate_ablation.latest_run("final_full", tmp_path) == str(newer)


def test_evaluator_exposes_custom_input_and_output_directories():
    source = Path("scripts/evaluate_ablation.py").read_text(encoding="utf-8")

    assert '"--ablation-dir"' in source
    assert '"--out-dir"' in source


def test_physical_latest_run_can_search_a_custom_ablation_root(tmp_path):
    older = tmp_path / "final_full_20260906_010000"
    newer = tmp_path / "final_full_20260906_020000"
    older.mkdir()
    newer.mkdir()
    (older / "best_model.pth").touch()
    (newer / "best_model.pth").touch()

    assert evaluate_ablation_physical.latest_run("final_full", tmp_path) == str(newer)


def test_physical_evaluator_exposes_custom_input_and_output_directories():
    source = Path("scripts/evaluate_ablation_physical.py").read_text(encoding="utf-8")

    assert '"--ablation-dir"' in source
    assert '"--out-dir"' in source
