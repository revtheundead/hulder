"""hulder.calibrate and hulder calibrate: the threshold check's recalibration gives (docs/design.md §4, §6)."""

import json

import numpy as np
import pytest
from synthetic import unchanged_scorer

import hulder
from hulder import cli


@pytest.fixture
def data():
    return unchanged_scorer(seed=0, target_fpr=0.05, n_benign=400, n_attack=300, candidate_fpr=0.2)


def _split(d):
    benign = d.labels == 0
    return d.candidate[benign], d.candidate[~benign]


def _write(path, benign, attack):
    rows = [(f"b{i}", s, 0) for i, s in enumerate(benign)] + [(f"a{i}", s, 1) for i, s in enumerate(attack)]
    path.write_text("".join(json.dumps({"id": i, "score": float(s), "label": lab}) + "\n" for i, s, lab in rows))
    return path


def test_calibrate_gives_the_recalibration_check_gives(data):
    report = hulder.check(data.reference, data.candidate, data.labels, threshold=data.threshold, target_fpr=0.05)
    assert hulder.calibrate(*_split(data), 0.05) == report.recalibration


def test_too_few_benign_gives_the_count_needed():
    fit = hulder.calibrate(np.arange(180.0), np.arange(50.0), 0.01)
    assert fit.threshold is None
    assert fit.benign_needed == 299
    assert fit.candidate_fnr is None


@pytest.mark.parametrize(
    ("benign", "attack", "match"),
    [
        ([], [1.0], "benign_scores"),
        ([1.0], [], "attack_scores"),
        ([[1.0]], [1.0], "benign_scores"),
        ([np.nan], [1.0], "not finite"),
        ([1.0], [np.inf], "not finite"),
    ],
)
def test_bad_scores_are_rejected(benign, attack, match):
    with pytest.raises(ValueError, match=match):
        hulder.calibrate(np.array(benign), np.array(attack), 0.05)


def test_the_command_prints_the_same_fit_as_json(data, tmp_path, capsys):
    path = _write(tmp_path / "s.jsonl", *_split(data))
    assert cli.run(["calibrate", str(path), "--target-fpr", "0.05", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    fit = hulder.calibrate(*_split(data), 0.05)
    assert out["calibration"]["threshold"] == fit.threshold
    assert out["calibration"]["candidate_fnr"]["value"] == fit.candidate_fnr.value
    assert (out["n_benign"], out["n_attack"], out["exit_code"]) == (400, 300, 0)


def test_the_command_prints_the_threshold_exactly(data, tmp_path, capsys):
    path = _write(tmp_path / "s.jsonl", *_split(data))
    assert cli.run(["calibrate", str(path), "--target-fpr", "0.05"]) == 0
    assert repr(hulder.calibrate(*_split(data), 0.05).threshold) in capsys.readouterr().out


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_the_command_exits_12_when_benign_are_too_few(tmp_path, capsys, extra):
    path = _write(tmp_path / "s.jsonl", np.arange(180.0), np.arange(50.0))
    assert cli.run(["calibrate", str(path), "--target-fpr", "0.01", *extra]) == 12
    assert "299" in capsys.readouterr().out


def test_one_label_only_is_a_tool_failure(tmp_path, capsys):
    path = _write(tmp_path / "s.jsonl", np.arange(10.0), [])
    assert cli.run(["calibrate", str(path), "--target-fpr", "0.05"]) == 1
    assert "attack_scores" in capsys.readouterr().err


def test_a_snapshot_is_a_usage_error(tmp_path):
    assert cli.run(["calibrate", str(tmp_path / "s.npz"), "--target-fpr", "0.05"]) == 2


def test_the_command_says_when_attacks_are_too_few(tmp_path, capsys):
    benign, attack = np.linspace(0.0, 1.0, 500), np.linspace(0.9, 2.0, 40)
    fit = hulder.calibrate(benign, attack, 0.05)
    assert fit.attacks_needed is not None
    path = _write(tmp_path / "s.jsonl", benign, attack)
    assert cli.run(["calibrate", str(path), "--target-fpr", "0.05"]) == 0
    assert f"About {fit.attacks_needed:,} attacks in all would avoid that." in capsys.readouterr().out


def test_input_format_reads_any_extension_as_jsonl(data, tmp_path):
    path = _write(tmp_path / "scores.txt", *_split(data))
    assert cli.run(["calibrate", str(path), "--target-fpr", "0.05", "--input-format", "jsonl"]) == 0


def test_a_snapshot_error_says_what_to_do_instead(tmp_path, capsys):
    assert cli.run(["calibrate", str(tmp_path / "s.npz"), "--target-fpr", "0.05"]) == 2
    assert "hulder.apply_probe" in capsys.readouterr().err
