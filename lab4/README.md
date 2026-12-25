# Лабораторная работа №4. Фильтрация SMS

Сравнение TF-IDF, Word2Vec, двух вариантов BiGRU и компактного англоязычного BERT.

## Запуск в PowerShell

Windows, Python 3.12.10. Для воспроизведения запуска на NVIDIA с CUDA 12.4 использованы команды

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 main.py
```

Для CPU достаточно пропустить отдельную установку torch. При отсутствии локальных данных main.py загружает SMS Spam Collection из UCI и предобученную модель google/bert_uncased_L-2_H-128_A-2 из Hugging Face. Для автономного запуска в data используются SMSSpamCollection, config.json, vocab.txt и model.safetensors из ревизии 30b0a37ccaaa32f332884b96992754e246e48c5f для трёх файлов BERT.

## Результаты

- [Метрики](outputs/metrics.json) содержат номера строк корпуса с единицы, соседей слов, кластеры, длительности, историю эпох и матрицы ошибок. Строки матриц соответствуют истинным классам ham, spam, столбцы — предсказанным.
- [Предсказания](outputs/predictions.csv) содержат ID сообщения, истинный класс и шесть прогнозов. Значение 1 означает spam.
- [Карта слов](outputs/words.png) и [кривые обучения](outputs/history.png) построены из результатов запуска.

main.py обучает модели и перезаписывает результаты. Для повторения разбиения используется seed 42. Время и численные результаты могут меняться на другом оборудовании.
