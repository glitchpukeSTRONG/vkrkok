# Переносимая сборка EduAudit для Windows

Сборка рассчитана на Windows x64 и поставляется как ZIP с `EduAudit.exe` и каталогом `_internal`. Python на компьютере для запуска сборки не требуется. Распакуйте каталог целиком. Учётные данные, сетевые снимки и результаты пользовательских запусков в дистрибутив не входят.

## Воспроизведение

Используйте 64-разрядный Python 3.12 и чистое виртуальное окружение Windows. Из корня репозитория выполните команды ниже.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r distribution/requirements-build.txt
.\.venv\Scripts\python.exe distribution/build_windows.py --work local/release-build/windows
```

`dist/EduAudit` содержит исполняемую программу и зависимости. `SHA256SUMS.txt` фиксирует содержимое каталога, `build.json` — размер и SHA-256 ZIP, SHA-256 программы и версии инструментов. Для повторной сборки задайте новый каталог внутри `local`. Скрипт копирует только перечисленные пакеты моделей и индекс сравнительных моделей.

Программа хранит историю в `%LOCALAPPDATA%\EduAudit`. Если выбрано обучение сравнительных моделей, отдельный дочерний процесс запускается тем же исполняемым файлом, а подготовленные данные и веса сохраняются в `research`. Python, Qt, библиотеки ML и их лицензии перечислены в каталоге `LICENSES`. [Рецепт сборки](../distribution/build_windows.py) · [Компоненты и лицензии](../distribution/dependencies.md) · [Документация Qt for Python](https://doc.qt.io/qtforpython-6/deployment/deployment-pyinstaller.html).

Впоследствии в исходники добавлен сценарий подготовки кандидата LinearSVC. В новой сборке дочерний процесс запускается через `--train-svc`. Сборка включает протоколы для отображения валидационных и тестовых метрик выпущенного пакета и метаданные scikit-learn, SciPy, NumPy и threadpoolctl для протокола обучения. Встроенный Python использует UTF-8, чтобы журнал обучения на русском читался в окне приложения. [Сценарий обучения и применения](user_guide.md#подготовка-модели-linearsvc) · [Параметры встроенного Python](https://www.pyinstaller.org/en/stable/spec-files.html#specifying-python-interpreter-options).
