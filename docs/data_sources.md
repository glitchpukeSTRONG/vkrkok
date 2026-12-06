# Источники данных и лицензии

## Атрибуция

Автор EduAudit — Кустарев Георгий Андреевич. Тема ВКР — «Интеллектуальный анализ и классификация веб-сайтов». В JSON каждого классификатора хранятся ФИО, тема ВКР и SHA-256 его бинарных компонентов. Авторство изменений отражается в [истории репозитория](https://github.com/glitchpukeSTRONG/vkrkok).

## Датасеты

| Источник | Роль | Условия по карточке источника |
|---|---|---|
| [DeepVK Cultura-Ru-Edu Annotations](https://huggingface.co/datasets/deepvk/cultura_ru_edu_llama3_annotations/tree/1082c2c8ac044d5fe1a9a27cb942e98ba7fa3110) | Тексты и машинные оценки 0–5, ревизия `1082c2c8ac044d5fe1a9a27cb942e98ba7fa3110` | Apache-2.0 |
| [UONLP CulturaX](https://huggingface.co/datasets/uonlp/CulturaX#license-information) | Источник русскоязычных документов в корпусе DeepVK | Карточка отсылает к лицензиям mC4 и OSCAR |
| [Hugging Face FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Источник части документов в корпусе DeepVK | ODC-By |
| [FineWeb-Edu Llama3 Annotations](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations/tree/72df4c92fb1b48beceb16016e8f695ec40a6c3a5) | Машинные англоязычные оценки 0–5 для изолированного эксперимента `ml.education_experiment` | ODC-By |

Поля исходного корпуса — `text`, `score`, `source` и `explanation`. После фильтрации в подготовленной выборке остаются русскоязычные строки CulturaX. Репозиторий содержит обученные параметры, словари признаков, манифесты и численные результаты. Сырые строки и дословные примеры ошибок остаются в локальной выборке. Пример для проверки можно найти по SHA-256 в метриках и подготовленных данных.

Для английского эксперимента опубликованы отпечаток выборки, параметры воспроизведения и агрегированные метрики. [Протокол источников](../reports/rpd_research_protocol.json).

Веса моделей сформированы при обучении EduAudit методом логистической регрессии и CatBoost. Формулы, входные признаки и правила проверки приведены в [архитектуре](architecture.md). Версии библиотек зафиксированы в [requirements.txt](../requirements.txt).

## Публикации

- Thuat Nguyen и др. *CulturaX: A Cleaned, Enormous, and Multilingual Dataset for Large Language Models in 167 Languages*. LREC-COLING 2024. [ACL Anthology](https://aclanthology.org/2024.lrec-main.377/).
- Guilherme Penedo и др. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*. NeurIPS 2024. [NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html).
