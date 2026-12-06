import csv
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.audit import audit_batch, inputs, read_input
from app.export import HEADERS, export
from app.fetcher import Fetcher
from app.models import SVC_DIR, SVC_KEY, current_dir, load_model, read_json
from app.storage import History
from ml.source import REPO, REV, repository

STYLE = """
QMainWindow, QWidget#page {background:#f4f6f7; color:#152e38;}
QWidget {font-size:14px; color:#18333d;}
QLabel#brand {background:#163743;color:white;font-size:23px;font-weight:700;padding:12px 20px;}
QTabWidget::pane {border:0;} QTabBar::tab {padding:11px 22px;background:#e6edef;}
QTabBar::tab:selected {background:white;color:#006658;border-bottom:3px solid #067c68;}
QPushButton {padding:7px 13px;background:white;border:1px solid #9aadb3;border-radius:4px;}
QPushButton:hover {background:#e5f4ed;} QPushButton#primary {background:#076858;color:white;}
QPushButton:disabled {background:#e7ebec;color:#6b7678;border-color:#c8d1d2;}
QLineEdit,QPlainTextEdit,QComboBox,QTableWidget {background:white;border:1px solid #afbec2;
selection-background-color:#c3e6dc;selection-color:#102c32;padding:4px;}
QHeaderView::section {background:#e2ebec;padding:6px;border:0;border-bottom:1px solid #b5c5c6;}
QTableWidget::item:selected {background:#c3e6dc;color:#102c32;}
QSplitter::handle {background:#b5c5c6;}
QProgressBar {border:1px solid #afbec2;background:white;text-align:center;border-radius:3px;}
QProgressBar::chunk {background:#93d0bb;} QLabel#heading {font-size:18px;font-weight:600;}
"""


class AuditWorker(QThread):
    row = Signal(dict)
    message = Signal(str)

    def __init__(self, history, items, package, name):
        super().__init__()
        self.history, self.items, self.package, self.name = (
            history,
            items,
            package,
            name,
        )
        self.stop = threading.Event()

    def run(self):
        run_id = None
        try:
            model = load_model(self.package, self.name) if self.name else None
            run_id = self.history.begin(len(self.items), model)
            for result in audit_batch(self.items, Fetcher(), model, self.stop):
                self.history.save(run_id, result)
                self.row.emit(asdict(result))
            state = "Остановлена" if self.stop.is_set() else "Завершена"
            self.history.finish(run_id, state)
            self.message.emit(f"Проверка № {run_id} · {state}")
        except Exception as exc:
            if run_id is not None:
                self.history.finish(run_id, "Ошибка")
            self.message.emit(f"Ошибка проверки — {exc}")


def button(text, action, primary=False):
    item = QPushButton(text)
    if primary:
        item.setObjectName("primary")
    item.clicked.connect(action)
    return item


class Results(QWidget):
    columns = ("original", "http", "access", "purpose", "probability", "decision", "review")

    def __init__(self):
        super().__init__()
        self.rows = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(
            ["Исходный URL", "HTTP", "Доступ", "Назначение", "Оценка", "Образовательная ценность", "Очередь"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in enumerate((58, 150, 178, 80, 204, 160), start=1):
            self.table.setColumnWidth(col, width)
        self.detail = QPlainTextEdit(readOnly=True)
        self.detail.setPlaceholderText(
            "Выберите страницу, чтобы увидеть заголовок, фрагмент и подробности проверки."
        )
        self.detail.setMinimumHeight(180)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.detail)
        split.setSizes([260, 185])
        layout.addWidget(split)
        self.table.itemSelectionChanged.connect(self.selected)
        self.save = button("Экспорт CSV / XLSX", self.export_dialog)
        self.save.setEnabled(False)
        layout.addWidget(self.save, alignment=Qt.AlignmentFlag.AlignRight)

    def clear(self):
        self.rows.clear()
        self.table.setRowCount(0)
        self.detail.clear()
        self.save.setEnabled(False)

    def append(self, row):
        n = len(self.rows)
        self.rows.append(row)
        self.table.insertRow(n)
        for col, key in enumerate(self.columns):
            value = row[key]
            if key == "access" and not value:
                value = row["outcome"]
            if key == "probability" and value is not None:
                value = f"{value:.1%}"
            label = "—" if value is None or value == "" else str(value)
            cell = QTableWidgetItem(label)
            cell.setToolTip(label)
            self.table.setItem(n, col, cell)
        self.save.setEnabled(True)

    def selected(self):
        i = self.table.currentRow()
        if 0 <= i < len(self.rows):
            row = self.rows[i]
            labels = (
                "discipline",
                "label",
                "title",
                "access",
                "outcome",
                "http",
                "purpose",
                "purpose_reason",
                "review",
                "decision",
                "probability",
                "value_reason",
                "error",
                "fragment",
                "original",
                "final",
                "checked",
                "model",
                "seconds",
                "line",
            )
            fields = []
            for key in labels:
                v = row[key]
                if v is not None and v != "":
                    fields.append(
                        f"{HEADERS[key]} · {v:.1%}"
                        if key == "probability"
                        else f"{HEADERS[key]} · {v}"
                    )
            self.detail.setPlainText("\n".join(fields))

    def export_dialog(self):
        path, fmt = QFileDialog.getSaveFileName(
            self, "Экспорт видимых строк", "EduAudit", "CSV (*.csv);;Excel (*.xlsx)"
        )
        if path:
            if not Path(path).suffix:
                path += ".xlsx" if "xlsx" in fmt else ".csv"
            try:
                export(path, self.rows)
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Ошибка экспорта", str(exc))


class Window(QMainWindow):
    def __init__(self, root, state_root=None):
        super().__init__()
        self.root = Path(root)
        self.state_root = Path(state_root) if state_root is not None else None
        self.history = History((self.state_root or self.root / "local") / "history.sqlite3")
        self.worker = self.training = self.package = None
        self.setWindowTitle("EduAudit · Аудит образовательных страниц")
        self.resize(1150, 780)
        self.setMinimumWidth(950)
        self.setFont(QFont("Inter", 10))
        self.setStyleSheet(STYLE)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        brand = QLabel("EduAudit")
        brand.setObjectName("brand")
        layout.addWidget(brand)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.setCentralWidget(panel)
        self.audit_tab()
        self.history_tab()
        self.model_tab()
        self.tabs.currentChanged.connect(self.tab_changed)
        self.refresh_models()
        self.refresh_runs()

    @property
    def training_root(self):
        return self.state_root / "research" if self.state_root is not None else self.root

    def page(self, name):
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 14, 18, 12)
        layout.setSpacing(9)
        self.tabs.addTab(page, name)
        return layout

    def audit_tab(self):
        page = self.page("Аудит")
        heading = QLabel("Страницы для проверки")
        heading.setObjectName("heading")
        page.addWidget(heading)
        self.urls = QPlainTextEdit()
        self.urls.setMaximumHeight(105)
        self.urls.setPlaceholderText("Вставьте по одному публичному URL на строку или импортируйте CSV с подписями")
        page.addWidget(self.urls)
        bar = QHBoxLayout()
        self.start = button("Начать аудит", self.start_audit, True)
        self.stop = button("Остановить", self.cancel_audit)
        self.stop.setEnabled(False)
        bar.addWidget(self.start)
        bar.addWidget(self.stop)
        bar.addWidget(button("Импорт TXT / CSV", self.import_urls))
        bar.addStretch()
        self.active_model = QLabel()
        bar.addWidget(self.active_model)
        page.addLayout(bar)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status = QLabel("Готово к проверке")
        page.addWidget(self.status)
        page.addWidget(self.progress)
        self.results = Results()
        page.addWidget(self.results, 1)

    def import_urls(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Список URL", "", "Списки (*.txt *.csv)"
        )
        if path:
            try:
                self.urls.appendPlainText(read_input(path, context=True))
            except (OSError, UnicodeError, ValueError, csv.Error) as exc:
                self.status.setText(f"Ошибка импорта — {exc}")

    def start_audit(self):
        if self.worker is not None:
            return
        items = inputs(self.urls.toPlainText(), context=True)
        if not items:
            self.status.setText("Введите хотя бы один URL или импортируйте файл")
            return
        self.results.clear()
        self.progress.setRange(0, len(items))
        self.progress.setValue(0)
        self.start.setEnabled(False)
        self.stop.setEnabled(True)
        self.status.setText(f"Проверяются страницы · строк {len(items)}")
        name = self.models.currentData()
        package = self.root / "models" / SVC_DIR if name == SVC_KEY else self.package
        self.worker = AuditWorker(self.history, items, package, name)
        self.worker.row.connect(self.add_result)
        self.worker.message.connect(self.status.setText)
        self.worker.finished.connect(self.audit_finished)
        self.worker.start()

    def add_result(self, row):
        self.results.append(row)
        self.progress.setValue(len(self.results.rows))

    def cancel_audit(self):
        if self.worker:
            self.worker.stop.set()
            self.stop.setEnabled(False)
            self.status.setText("Завершаются активные запросы")

    def audit_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.start.setEnabled(True)
        self.stop.setEnabled(False)
        self.refresh_runs()

    def history_tab(self):
        page = self.page("История")
        bar = QHBoxLayout()
        self.runs = QComboBox()
        self.runs.currentIndexChanged.connect(self.search)
        self.query = QLineEdit()
        self.query.setPlaceholderText("URL, заголовок, подпись или дисциплина")
        self.query.returnPressed.connect(self.search)
        self.filter = QComboBox()
        self.filter.currentIndexChanged.connect(self.search)
        bar.addWidget(self.runs)
        bar.addWidget(self.query, 1)
        bar.addWidget(self.filter)
        bar.addWidget(button("Найти", self.search))
        page.addLayout(bar)
        self.previous = Results()
        page.addWidget(self.previous, 1)

    def refresh_runs(self):
        selected = self.runs.currentData()
        self.runs.blockSignals(True)
        self.runs.clear()
        self.runs.addItem("Все проверки", None)
        for r in self.history.runs():
            self.runs.addItem(
                f"№ {r['id']} · {r['started'][:16]} · {r['state']}", r["id"]
            )
        self.runs.setCurrentIndex(max(0, self.runs.findData(selected)))
        self.runs.blockSignals(False)
        outcome = self.filter.currentData()
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.addItem("Все статусы", "")
        with self.history.connection() as db:
            for row in db.execute(
                "SELECT DISTINCT outcome FROM results ORDER BY outcome"
            ):
                self.filter.addItem(row[0], row[0])
        self.filter.setCurrentIndex(max(0, self.filter.findData(outcome)))
        self.filter.blockSignals(False)
        if self.tabs.currentIndex() == 1:
            self.search()

    def search(self):
        self.previous.clear()
        for row in self.history.search(
            self.query.text(), self.filter.currentData() or "", self.runs.currentData()
        ):
            self.previous.append(row)

    def tab_changed(self, index):
        if index == 1:
            self.refresh_runs()

    def model_tab(self):
        page = self.page("Модели и обучение")
        form = QFormLayout()
        self.models = QComboBox()
        self.models.currentIndexChanged.connect(self.model_changed)
        self.dataset = QLineEdit(f"https://huggingface.co/datasets/{REPO}")
        self.revision = QLineEdit(REV)
        form.addRow("Модель для следующих проверок", self.models)
        form.addRow("Открытый датасет", self.dataset)
        form.addRow("Ревизия (SHA)", self.revision)
        page.addLayout(form)
        self.stats = QPlainTextEdit(readOnly=True)
        page.addWidget(self.stats, 1)
        bar = QHBoxLayout()
        self.train = button("Обучить сравнительные модели", self.start_training, True)
        self.kill = button("Остановить обучение", self.cancel_training)
        self.kill.setEnabled(False)
        bar.addWidget(self.train)
        bar.addWidget(self.kill)
        bar.addStretch()
        page.addLayout(bar)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(300)
        self.log.setPlaceholderText("Здесь появятся этапы загрузки и обучения")
        page.addWidget(self.log, 1)

    def refresh_models(self):
        chosen = self.models.currentData()
        self.models.blockSignals(True)
        self.models.clear()
        self.models.addItem("Только доступность и текст", None)
        self.metrics = {}
        self.package = None
        svc = self.root / "models" / SVC_DIR
        if (svc / "svc.json").is_file() and (svc / "svc.npz").is_file():
            self.models.addItem("LinearSVC · символьный TF-IDF", SVC_KEY)
        issue = ""
        try:
            trained = self.training_root if (self.training_root / "reports/metrics.json").is_file() else self.root
            self.package = current_dir(trained / "models")
            self.metrics = read_json(self.package / "metrics.json")
            for key, label in (
                ("model1", "TF-IDF и логистическая регрессия"),
                ("model2", "SVD, признаки текста и CatBoost"),
            ):
                if key in self.metrics["models"] and (self.package / f"{key}.json").is_file():
                    self.models.addItem(label, key)
        except FileNotFoundError:
            issue = (
                "Обучите модели на открытом корпусе. "
                "Уже доступна проверка ссылок и извлечение текста."
            )
        except (ValueError, OSError, KeyError) as exc:
            issue = f"Ошибка чтения комплекта моделей — {exc}"
        default = SVC_KEY if self.models.findData(SVC_KEY) >= 0 else self.metrics.get("preferred")
        selected = self.models.findData(chosen if chosen is not None else default)
        self.models.setCurrentIndex(max(0, selected if selected >= 0 else self.models.findData(default)))
        self.models.blockSignals(False)
        self.model_changed()
        if issue and not self.models.currentData():
            self.stats.setPlainText(issue)

    def model_changed(self):
        name = self.models.currentData()
        self.active_model.setText(self.models.currentText())
        if not name:
            self.stats.setPlainText("Для аудита выбрана только техническая проверка.")
            return
        if name == SVC_KEY:
            self.stats.setPlainText(
                "Основная модель · LinearSVC и символьный TF-IDF\n"
                "Русский и английский видимый текст, заголовок и подзаголовки.\n\n"
                "В результатах показываются класс и знаковая оценка относительно порога. "
                "Колонка вероятности предназначена для сравнительных моделей.\n"
                "При недостатке видимого текста или признаков словаря указывается причина.\n\n"
                "Обучение из этой вкладки обновляет сравнительные модели. "
                "Воспроизведение LinearSVC описано в документации."
            )
            return
        m = self.metrics["models"][name]
        lines = [
            self.models.currentText(),
            f"Версия {self.metrics['version']}",
            f"Ревизия данных {self.metrics['dataset']['revision']}",
            "",
        ]
        for s in ("train", "validation", "test"):
            lines.append(
                f"{s:12}  Accuracy {m[s]['accuracy']:.3f}     macro-F1 {m[s]['macro_f1']:.3f}"
            )
        lines.extend(
            [
                "",
                f"CV macro-F1 · {self.metrics['cv'][name]['mean']:.3f}",
                f"Порог класса 1 · {m['threshold']:.2f}     Зона проверки ±{m['margin']:.3f}",
                f"Обучение · {m['fit_seconds']:.2f} с ({self.metrics['device']})",
                "Вероятность отражает оценку модели по шкале корпуса. "
                "Научную достоверность и пригодность для дисциплины проверяет специалист.",
            ]
        )
        self.stats.setPlainText("\n".join(lines))

    def start_training(self):
        if self.training is not None:
            return
        try:
            repo = repository(self.dataset.text())
        except ValueError as exc:
            self.log.setPlainText(str(exc))
            return
        self.train.setEnabled(False)
        self.kill.setEnabled(True)
        self.log.setPlainText("Подготовка корпуса…")
        self.training = QProcess(self)
        destination = self.training_root
        destination.mkdir(parents=True, exist_ok=True)
        self.training.setWorkingDirectory(str(destination))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.training.setProcessEnvironment(env)
        self.training.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.training.readyReadStandardOutput.connect(self.training_output)
        self.training.finished.connect(self.training_done)
        self.training.errorOccurred.connect(self.training_error)
        entry = ["--train-legacy"] if getattr(sys, "frozen", False) else ["-u", "-X", "utf8", "-m", "ml.train"]
        self.training.start(sys.executable, entry + ["--dataset", repo, "--revision", self.revision.text().strip()])

    def training_output(self):
        data = (
            bytes(self.training.readAllStandardOutput())
            .decode("utf-8", errors="replace")
            .strip()
        )
        if data:
            self.log.appendPlainText(data)

    def cancel_training(self):
        if self.training:
            self.kill.setEnabled(False)
            self.log.appendPlainText("Запрошена остановка обучения")
            self.training.kill()

    def training_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.log.appendPlainText(self.training.errorString())
            self.training_done(-1)

    def training_done(self, code, *_):
        self.training_output()
        self.log.appendPlainText(
            "Модели сохранены" if code == 0 else f"Процесс завершён с кодом {code}"
        )
        self.training.deleteLater()
        self.training = None
        self.train.setEnabled(True)
        self.kill.setEnabled(False)
        self.refresh_models()

    def closeEvent(self, event):
        if self.worker or self.training:
            self.cancel_audit()
            self.cancel_training()
            self.statusBar().showMessage("Дождитесь остановки задач и закройте окно")
            event.ignore()
        else:
            event.accept()
