import json

import pytest

from ml.domain_trial import create_transforms, fit, shard


def test_technical_vocabulary_preserves_language_names():
    tokenize = create_transforms()["technical_word"].build_tokenizer()
    assert tokenize("c++ c# f# .net r c") == ["c++", "c#", "f#", ".net", "r", "c"]


def test_fit_rejects_reserved_test_domain_without_opening_test(tmp_path):
    manifest = {
        "hosts": {
            "train": ["training.example"],
            "validation": ["validation.example"],
            "test": ["training.example"],
        },
    }
    (tmp_path / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Доменная группа"):
        fit(tmp_path, tmp_path / "out", None, 10)


def test_test_file_mutation_invalidates_the_manifest(tmp_path):
    path = tmp_path / "test.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="контрольная сумма test"):
        shard(tmp_path, "test", {"files": {path.name: "0" * 64}})
