import json

import numpy as np
import pytest

from ml import svc_assurance, svc_release


def test_control_rejects_directory_with_test(tmp_path):
    for name in svc_release.FIT_FILES | {"test.json"}:
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="только train, validation"):
        svc_release.load_control(tmp_path)


def test_control_rejects_modified_manifest(tmp_path):
    for name in svc_release.FIT_FILES:
        (tmp_path / name).write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="контрольного корпуса"):
        svc_release.load_control(tmp_path)


def test_refusal_counts_positive_abstentions_in_full_recall():
    p = np.array([0.25, 0.375, 0.5, 0.625, 0.75])
    decisions = svc_assurance.select(p, 0.5, 0.125, np.array([True, True, True, False, True]))
    assert decisions.tolist() == [0, -1, -1, -1, 1]
    y = np.array([0, 0, 1, 1, 1])
    card = svc_assurance.selective(y, decisions, y)
    assert card["coverage"] == 0.4
    assert card["risk"] == 0
    assert card["accepted"]["recall"] == 1
    assert card["full_positive_recall"] == 1 / 3
    assert card["rejected_by_label"] == [1, 2]


def test_sigmoid_preserves_signed_margin_order():
    scores = np.array([-3.0, -1.0, 1.0, 3.0])
    params = svc_assurance.calibration(scores, np.array([0, 0, 1, 1]))
    probabilities = svc_assurance.calibrated(scores, params)
    assert (np.diff(probabilities) > 0).all()
    assert 0 < probabilities[0] < probabilities[-1] < 1


def test_tuning_rejects_any_holdout_in_its_input_folder(tmp_path):
    for name in ("calibration.json", "tune.json", "holdout.json"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="только файлы калибровки"):
        svc_assurance.fit(tmp_path, None, None, None)


def test_short_text_refusal_applies_across_languages():
    assert not svc_assurance.sufficient_text("An introduction to Python")
    assert not svc_assurance.sufficient_text("Введение в программирование на языке Python")
    assert svc_assurance.sufficient_text(
        "A short review demonstrates how the selection routine handles a text with enough "
        "words to make a decision about its language-independent length."
    )
