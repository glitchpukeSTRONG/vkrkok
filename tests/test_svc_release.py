import ast
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pytest

from ml import svc_assurance, svc_colab, svc_release


ROOT = Path(__file__).resolve().parents[1]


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


def test_colab_notebook_pins_the_runner_and_has_no_saved_outputs():
    notebook = json.loads((ROOT / "notebooks/linear_svc_t4.ipynb").read_bytes())
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for cell in code:
        ast.parse("".join(cell["source"]))
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
    setup = "".join(code[2]["source"])
    runner = (ROOT / "ml/svc_colab.py").read_bytes()
    blob = hashlib.sha1(f"blob {len(runner)}\0".encode() + runner).hexdigest()
    assert re.search(r"runner_blob = '([0-9a-f]{40})'", setup)[1] == blob
    assert re.search(r"runner_sha256 = '([0-9a-f]{64})'", setup)[1] == hashlib.sha256(runner).hexdigest()
    assert "'ml.svc_colab'" in "".join(code[3]["source"])


def test_colab_compares_members_independently_of_zip_platform(tmp_path):
    windows, linux = (tmp_path / f"{os_name}.npz" for os_name in ("windows", "linux"))
    for path, system in ((windows, 0), (linux, 3)):
        with ZipFile(path, "w") as archive:
            for name in ("idf.npy", "weights.npy"):
                member = ZipInfo(name)
                member.create_system = system
                archive.writestr(member, name.encode())
    assert windows.read_bytes() != linux.read_bytes()
    comparisons = svc_colab.compare_payloads(windows, linux)
    for name in ("idf.npy", "weights.npy"):
        expected = hashlib.sha256(name.encode()).hexdigest()
        assert comparisons[name] == {"published_sha256": expected, "rebuilt_sha256": expected}


def test_colab_rejects_overwriting_the_reference_package(tmp_path):
    with pytest.raises(ValueError, match="отдельный каталог"):
        svc_colab.reproduce(tmp_path / "input", tmp_path, tmp_path, 10)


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
