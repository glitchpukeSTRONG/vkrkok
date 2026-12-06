"""Измерение пакетного аудита на изолированном HTTP-стенде."""

import argparse
import ctypes
import http.client
import json
import os
import platform
import statistics
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from app.audit import audit_batch
from app.export import export
from app.fetcher import Fetcher, Reply, budget
from app.models import SVC_DIR, SVC_KEY, LinearSVCAdapter, current_dir, load_model
from app.storage import History

BODY = (
    '<html lang="ru"><head><title>Учебная библиотека Севера</title></head>'
    "<body><main><h1>Учебная библиотека Севера</h1>"
    + "<p>Геология. Лекция объясняет строение минералов. Приведены примеры и задания. "
    "Практическая работа предлагает сравнить три образца и составить вывод.</p>"
    * 35
    + "</main></body></html>"
).encode()
BODY_EN = (
    '<html lang="en"><title>Geology exercises</title><article><h1>Minerals</h1>'
    + '<p>This lesson describes how minerals form. Compare the three samples and explain '
    'how temperature affects their crystal structure. Consider the worked example before '
    'solving the exercise.</p>' * 27 + '</article></html>'
).encode()
ROBOTS = b"User-agent: *\nDisallow: /blocked/\n"
ARMS = ("rules", "model1", "model2", SVC_KEY)
CASES = ("ok",) * 7 + ("missing", "blocked", "login")
HOSTS = 72
HOST_NAMES = frozenset(f"bench-{i}.example" for i in range(HOSTS))
DELAY = 0.025


class StandHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        kind = self.path.split("/")[1]
        if kind == "robots.txt":
            code, mime, body = 200, "text/plain", ROBOTS
        else:
            time.sleep(DELAY)
            code = 404 if kind == "missing" else 200
            mime = "text/html; charset=utf-8"
            body = b"<title>Page not found</title>" if code == 404 else BODY
            if kind == "ok-en":
                body = BODY_EN
            if kind == "login":
                body = b'<title>Sign in</title><h1>Sign in</h1><input type="password">'
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def local_transport():
    with ThreadingHTTPServer(("127.0.0.1", 0), StandHandler) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()

        def transport(url, limit, deadline, stop):
            address = urlsplit(url)
            if address.hostname not in HOST_NAMES:
                raise ValueError("Вне фиксированного локального стенда")
            conn = http.client.HTTPConnection(
                "127.0.0.1", server.server_port, timeout=budget(deadline, stop, url)
            )
            try:
                conn.request("GET", address.path, headers={"Host": address.hostname})
                response = conn.getresponse()
                body = response.read(limit + 1)
                if len(body) > limit or address.path.startswith("/blocked/"):
                    raise ValueError("Нарушена конфигурация стенда или проверка robots.txt")
                return Reply(
                    url, response.status, {k.lower(): v for k, v in response.getheaders()}, body
                )
            finally:
                conn.close()

        try:
            yield transport
        finally:
            server.shutdown()
            thread.join()


def rss_reader():
    if os.name == "nt":

        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "peak_ws",
                    "ws",
                    "peak_paged",
                    "paged",
                    "peak_nonpaged",
                    "nonpaged",
                    "page",
                    "peak_page",
                )
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        handle = kernel.GetCurrentProcess()
        memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32)

        def working_set():
            values = Counters()
            values.cb = ctypes.sizeof(values)
            if not memory(handle, ctypes.byref(values), values.cb):
                raise ctypes.WinError(ctypes.get_last_error())
            return values.ws

        return working_set

    def proc_rss():
        fields = Path("/proc/self/statm").read_text().split()
        return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")

    return proc_rss


def measure(count, model, transport, dest, sample_rss):
    cases = ("ok", "ok-en") * 3 + CASES[6:] if isinstance(model, LinearSVCAdapter) else CASES
    items = [
        (
            i + 1,
            f"http://bench-{i % HOSTS}.example/{cases[i % 10]}/{i}",
            "Учебная библиотека Севера по геологии",
            "Контрольный стенд",
        )
        for i in range(count)
    ]
    baseline = sample_rss()
    samples, finish = [baseline], threading.Event()

    def sample():
        while not finish.wait(0.025):
            samples.append(sample_rss())

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        start = time.perf_counter()
        rows = list(audit_batch(items, Fetcher(transport), model, threading.Event()))
        parsed = time.perf_counter()
        outcomes = Counter(row.outcome for row in rows)
        expected = {
            "Ошибка HTTP": count // 10,
            "Ограничение robots.txt": count // 10,
            "Требуется вход": count // 10,
            "Оценено" if model else "Текст извлечён": count * 7 // 10,
        }
        if len(rows) != count or outcomes != expected:
            raise RuntimeError(f"Стенд дал неожиданные итоги: {outcomes}")
        history = History(dest / "history.sqlite3")
        run = history.begin(count, model)
        for row in rows:
            history.save(run, row)
        history.finish(run, "Завершён")
        saved = time.perf_counter()
        stored = history.search(run_id=run)
        assert len(stored) == count
        export(dest / "audit.xlsx", stored)
        end = time.perf_counter()
        samples.append(sample_rss())
    finally:
        finish.set()
        thread.join()
    return dict(
        audit_s=parsed - start,
        sqlite_s=saved - parsed,
        read_xlsx_s=end - saved,
        total_s=end - start,
        audit_urls_s=count / (parsed - start),
        rss_before_mib=baseline / 2**20,
        rss_peak_mib=max(samples) / 2**20,
        rss_increase_mib=(max(samples) - baseline) / 2**20,
        outcomes=dict(outcomes),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", nargs="+", type=int, default=(100, 500, 1000))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 10 or n % 10 for n in args.sizes):
        parser.error(
            "Нужен хотя бы один повтор. Число адресов должно быть положительным и кратным 10."
        )
    read_rss = rss_reader()
    package = current_dir()
    results = []
    with local_transport() as transport:
        for arm in args.arms:
            model_path = Path("models") / SVC_DIR if arm == SVC_KEY else package
            model = None if arm == "rules" else load_model(model_path, arm)
            for count in args.sizes:
                runs = []
                for _ in range(args.repeats):
                    with tempfile.TemporaryDirectory() as work:
                        runs.append(measure(count, model, transport, Path(work), read_rss))
                metrics = {
                    k: round(statistics.median(r[k] for r in runs), 4)
                    for k in runs[0]
                    if k != "outcomes"
                }
                results.append(dict(arm=arm, model_package=model_path.name if model else None,
                                    addresses=count, median=metrics, measurements=runs))
                print(arm, count, metrics, flush=True)
            del model
    report = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
        active_model_package=package.name,
        repeats=args.repeats,
        hosts=HOSTS,
        http_body_bytes=len(BODY),
        server_delay_s=DELAY,
        rss_sampling_s=0.025,
        results=results,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
