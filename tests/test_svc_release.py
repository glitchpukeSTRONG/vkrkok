import json

import pytest

from ml import svc_release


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
