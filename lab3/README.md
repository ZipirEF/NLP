# Лабораторная работа №3. Классическое машинное обучение в NLP

Классификация SMS на ham/spam, полнотекстовый поиск по инвертированному индексу с ранжированием Okapi BM25 и выделение тем методом LDA на корпусе SMS Spam Collection из предыдущих лабораторных работ.

## Запуск

Среда эксперимента — Windows, CPython 3.12.10. Из корня проекта в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 main.py
```

По умолчанию программа использует `data/SMSSpamCollection`. Если локального файла нет, он скачивается из UCI. Аргумент `--dataset` позволяет указать путь к локальному корпусу TSV с полями `ham`/`spam` и текстом, `--output` задаёт каталог результатов. Ручные интерпретации в отчёте относятся к эксперименту на исходном корпусе.

Для произвольного поискового запроса:

```powershell
.\.venv\Scripts\python.exe -X utf8 main.py --query "free prize cash claim"
```

## Файлы

| Путь | Содержимое |
|---|---|
| `main.py` | Загрузка SMS, векторизация, классификация, BM25 и LDA |
| `report.py` | Генерация отчёта из результатов и качественные интерпретации |
| `outputs/REPORT.md` | Методика, формулы, все результаты и выводы |
| `outputs/metrics.json` | Матрицы признаков, метрики, параметры индекса и результаты LDA |
| `outputs/split_ids.json` | Идентификаторы обучающей и тестовой выборок |
| `outputs/predictions.csv` | Истинные метки, тексты и предсказания обеих моделей |
| `outputs/confusion_matrix.png` | Матрицы ошибок классификаторов |
| `outputs/inverted_index.json` | Отображение токенов в списки ID документов |
| `outputs/search_results.csv` | Пять результатов BM25 по каждому из трёх запросов |
| `outputs/coherence.csv`, `outputs/coherence.png` | Эксперимент по выбору K |
| `outputs/topics.csv` | Десять слов каждой выбранной темы с вероятностями |

В CSV и JSON идентификатор документа — номер строки исходного TSV, начиная с 1. Для классификации удалены повторяющиеся последовательности токенов перед стратифицированным разделением с seed 42. Поиск и LDA используют полный исходный корпус.

## Источник данных

SMS Spam Collection, Tiago Almeida и José María Gómez Hidalgo, UCI Machine Learning Repository, CC BY 4.0. [Карточка датасета](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
