import asyncio
import json
import socket
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest

from app.fetcher import FetchError, Fetcher, PinnedBackend, Reply
from app.models import LinearSVCAdapter
from app.svc_package import import_package, sha256, write_package
from ml.svc_training import prepare_data, validate_candidate

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "models" / "linear-svc"
METRICS = {"validation": {
    "n": 106, "accuracy": 1.0, "macro_f1": 1.0, "balanced_accuracy": 1.0, "recall": 1.0,
}}


def archive_bytes(items):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in items.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_direct_corpus_checks_source_and_checksum(tmp_path):
    payload = archive_bytes({
        "split_manifest.json": b"{}", "train.json": b"[]", "validation.json": b"[]",
    })
    requests = []

    def transport(url, limit, *_):
        requests.append(url)
        if url.endswith("/robots.txt"):
            return Reply(url, 404, {}, b"")
        if url.endswith("/redirect"):
            return Reply(url, 302, {"location": "https://other.example/corpus.zip"}, b"")
        assert limit >= len(payload)
        return Reply(url, 200, {}, payload)

    prefix = "https://raw.githubusercontent.com/"
    with pytest.raises(FetchError, match="разрешённого HTTPS"):
        prepare_data(prefix + "redirect", sha256(payload), tmp_path / "redirect",
                     transport)
    assert all(url.startswith(prefix) for url in requests)
    for rejected in ("http://raw.githubusercontent.com/corpus.zip",
                     "https://other.example/corpus.zip", "https://127.0.0.1/corpus.zip"):
        with pytest.raises(FetchError):
            prepare_data(rejected, sha256(payload), tmp_path / "blocked",
                         transport)
        (tmp_path / "blocked").rmdir()
    with pytest.raises(ValueError, match="SHA-256.*не совпал"):
        prepare_data(prefix + "corpus.zip", "0" * 64, tmp_path / "mismatch",
                     transport)
    dataset = tmp_path / "verified"
    proof = prepare_data(prefix + "corpus.zip", sha256(payload), dataset,
                         transport)
    assert proof["archive_sha256"] == sha256(payload)
    assert (dataset / "train.json").read_bytes() == b"[]"


def test_local_archive_rejects_test_split(tmp_path):
    archive = tmp_path / "dataset.zip"
    archive.write_bytes(archive_bytes({
        "split_manifest.json": b"{}", "train.json": b"[]", "test.json": b"[]",
    }))
    with pytest.raises(ValueError, match="состав"):
        prepare_data(str(archive), "", tmp_path / "extracted")


def test_package_roundtrip_and_corruption(tmp_path):
    archive = tmp_path / "model3.zip"
    write_package(archive, PACKAGE, METRICS)
    restored = tmp_path / "restored"
    assert import_package(archive, restored) == METRICS
    src, dst = LinearSVCAdapter(PACKAGE), LinearSVCAdapter(restored)
    assert np.array_equal(src.weights, dst.weights)
    assert src.threshold == dst.threshold
    with ZipFile(archive) as handle:
        files = {name: handle.read(name) for name in handle.namelist()}
    assert "model3.npz" in files
    files["metrics.json"] = json.dumps({}).encode()
    archive.write_bytes(archive_bytes(files))
    with pytest.raises(ValueError, match="контрольные суммы"):
        import_package(archive, tmp_path / "invalid")


def test_candidate_below_release_is_not_verified():
    class Model:
        threshold = 0.0

        def __init__(self, values):
            self.values = np.array(values)

        def margins(self, rows):
            assert len(rows) == 2
            return self.values

    validation = [{"label": 0}, {"label": 1}]
    reference = Model([-1, 1])
    assert validate_candidate(reference, reference, validation)["verified"]
    assert not validate_candidate(Model([1, 1]), reference, validation)["verified"]


@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.1.2.3", "100.64.0.1", "169.254.169.254",
    "168.63.129.16", "240.0.0.1", "::1", "fc00::1", "fe80::1",
    "::ffff:7f00:1", "2002:7f00:1::1", "2001:0:1234::1", "64:ff9b::a00:1",
])
def test_rebinding_after_redirect_is_rejected(monkeypatch, address):
    domain = "raw.githubusercontent.com"
    origin = f"https://{domain}"
    calls = []
    selected = []

    def resolve(host, port, **_):
        assert host == domain and port == 443
        calls.append(host)
        ip = address if len(calls) == 3 else "93.184.216.34"
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        # Один закрытый ответ блокирует переход даже вместе с публичным.
        return [
            (socket.AF_INET, 1, 6, "", ("93.184.216.34", port)),
            (family, 1, 6, "", (ip, port)),
        ]

    async def connected(url, limit, deadline, stop, backend):
        selected.append((url, backend.host, backend.address))
        if url.endswith("/robots.txt"):
            return Reply(url, 404, {}, b"")
        return Reply(url, 302, {"location": "/payload.zip"}, b"")

    monkeypatch.setattr("app.fetcher.socket.getaddrinfo", resolve)
    monkeypatch.setattr("app.fetcher.get_connected", connected)
    with pytest.raises(FetchError, match="DNS содержит непубличный"):
        Fetcher(allowed_origins={origin}).fetch(origin + "/first", Event())
    assert len(calls) == 3
    assert selected == [
        (origin + "/robots.txt", domain, "93.184.216.34"),
        (origin + "/first", domain, "93.184.216.34"),
    ]


def test_https_downgrade_and_robots_redirect_are_blocked():
    origin = "https://raw.githubusercontent.com"
    for downgrade_robots in (True, False):
        checked = []

        def transport(url, *_):
            checked.append(url)
            if url.endswith("/robots.txt") and not downgrade_robots:
                return Reply(url, 404, {}, b"")
            return Reply(url, 302, {"location": "http://raw.githubusercontent.com/next"}, b"")

        with pytest.raises(FetchError, match="разрешённого HTTPS"):
            Fetcher(transport, allowed_origins={origin}).fetch(
                origin + "/initial", Event(), https_only=True,
            )
        assert all(url.startswith(origin + "/") for url in checked)


@pytest.mark.parametrize("ip", ["93.184.216.34", "2606:4700:4700::1111"])
def test_backend_receives_only_the_pinned_numeric_ip(monkeypatch, ip):
    seen = []

    async def dial(backend, host, port, **_):
        seen.append((host, port))
        return object()

    def forbid_resolution(*_, **__):
        pytest.fail("Соединение обращается к DNS после закрепления адреса")

    monkeypatch.setattr(PinnedBackend.__bases__[0], "connect_tcp", dial)
    monkeypatch.setattr("socket.getaddrinfo", forbid_resolution)
    backend = PinnedBackend("raw.githubusercontent.com", 443, ip)
    asyncio.run(backend.connect_tcp("raw.githubusercontent.com", 443))
    assert seen == [(ip, 443)]


@pytest.mark.parametrize(("family", "ip"), [
    (socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"),
])
def test_numeric_dial_never_calls_dns(monkeypatch, family, ip):
    """Локальный сокет проверяет фактический вызов нижележащего транспорта."""
    def forbid_resolution(*_, **__):
        pytest.fail("Транспорт разрешает имя при числовом адресе")

    with socket.socket(family, socket.SOCK_STREAM) as server:
        try:
            server.bind((ip, 0))
        except OSError:
            pytest.skip(f"Недоступен интерфейс {ip}")
        server.listen()
        port = server.getsockname()[1]
        monkeypatch.setattr("socket.getaddrinfo", forbid_resolution)
        monkeypatch.setattr("anyio.getaddrinfo", forbid_resolution)

        async def connect():
            backend = PinnedBackend("raw.githubusercontent.com", port, ip)
            stream = await backend.connect_tcp("raw.githubusercontent.com", port)
            await stream.aclose()

        asyncio.run(connect())
        with server.accept()[0]:
            pass


def test_process_exit_before_selection_replace_preserves_previous(tmp_path):
    from app.svc_package import read_selection, write_selection

    write_selection(tmp_path, ("svc", None, {}), ("model1", None, {}))
    child = """
import os
import sys
from pathlib import Path
from app.svc_package import write_selection
Path.replace = lambda *_: os._exit(47)
write_selection(Path(sys.argv[1]), ('model2', None, {}), ('svc', None, {}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path)], cwd=ROOT, timeout=30,
    )
    assert proc.returncode == 47
    assert read_selection(tmp_path) == (("svc", None, {}), ("model1", None, {}))
