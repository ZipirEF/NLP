import csv
import json
from collections import defaultdict
from pathlib import Path


ORIGINAL_SHA256 = '7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d'
ERROR_ANALYSIS = {
    (496, 'ham', 'spam'): 'Это вопрос о свободном времени и возможности позвонить. Токены free, call и now имеют самые большие положительные вклады в решение SVM. В спаме они часто относятся к бесплатной услуге или призыву к действию, а здесь описывают обычный разговор. Контекст меняет смысл слов, но модель использует униграммы.',
    (2380, 'ham', 'spam'): 'Сообщение уведомляет о добавлении в список контактов и описывает сервис отправки SMS. Лексика mobile, sms и части адреса www и com сдвигают решение в сторону spam. Текст действительно похож на рекламу, хотя метка корпуса — ham. По одним словам трудно различить сервисное уведомление и нежелательную рассылку.',
    (2664, 'spam', 'ham'): 'Сообщение имитирует личное общение и содержит вопросы о собеседнике. Токены what, me, i и how дают отрицательные вклады в решение SVM. Слова chat и sexy сами по себе не компенсируют признаки разговорного стиля. Такая форма характерна и для обычных сообщений.',
    (2822, 'spam', 'ham'): 'Здесь рекламируется заказ цветов к Рождеству. Слова order и call и номер 0800 смещают оценку в сторону spam, но place, tomorrow, too и late — в сторону ham. Необычная для корпуса тематика заказа цветов и срочная бытовая лексика затрудняют распознавание.',
    (4214, 'spam', 'ham'): 'Текст похож на служебное уведомление о пропущенном вызове. Несмотря на номер телефона и положительные вклады call и message, слова but и left тянут решение к ham. Без структуры сообщения или сведений об отправителе подобное уведомление трудно отличить от обычного сервиса связи.',
}
TOPIC_ANALYSIS = {
    ('good', 'got', 'like', 'come', 'time', 'just', 'day', 'home', 'know', 'going'): (
        'Повседневное общение и планы',
        'Слова come, home, going, day и time относятся к перемещениям, встречам и планированию времени. Good, like и know характерны для разговорной речи. Тема объединяет личную переписку и бытовые ситуации.',
    ),
    ('free', 'send', 'text', 'want', 'just', 'txt', 'stop', 'mobile', 'reply', 'pls'): (
        'Мобильные услуги и SMS-рассылки',
        'Free и mobile связаны с рекламируемыми мобильными услугами. Send, text, txt и reply обозначают инструкции отправить сообщение или ответить, stop характерно для отказа от рассылки. Разговорные want, just и pls показывают, что эта тема включает также обычные просьбы об ответе.',
    ),
}


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def cell(text):
    return text.replace('|', r'\|').replace('\n', ' ').replace('\r', ' ')


def generate_report(output):
    metrics = json.loads((output / 'metrics.json').read_text(encoding='utf-8'))
    classification = metrics['classification']
    features = classification['features']
    scores = classification['scores']
    search = metrics['search']
    lda = metrics['lda']
    corpus_count = metrics['documents']
    unique_count = metrics['classification_documents']
    parts = [f'''# Лабораторная работа №3. Классическое машинное обучение в NLP

## 1. Цель работы и данные

Цель работы — реализовать статистическую векторизацию текстов, классификацию SMS, полнотекстовый поиск по BM25 и тематическое моделирование LDA.

Использован англоязычный корпус [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (UCI, CC BY 4.0) из предыдущих лабораторных работ. В исходном файле {corpus_count} непустых сообщений, идентификатор соответствует номеру строки файла. Целевая переменная принимает значения `ham` (обычное сообщение) и `spam` (нежелательное сообщение).

Для классификации тексты приведены к нижнему регистру и токенизированы по последовательностям букв и цифр с сохранением внутренних апострофов. Пунктуация используется как разделитель. Числа и стоп-слова сохранены, поскольку они могут быть полезны при распознавании SMS-спама. В исходном виде уникальны {metrics['exact_unique']} текстов. До разделения удалены повторяющиеся последовательности токенов, всего {corpus_count - unique_count} записей. Это предотвращает пересечение выборок по нормализованным последовательностям токенов. При поиске и LDA использованы все исходные записи.

Разделение для классификации стратифицированное, Train/Test 80/20, random_state = {metrics['seed']}.

| Класс | Исходный корпус | Train | Test |
|---|---:|---:|---:|
''']
    for label in ('ham', 'spam'):
        parts.append(f"| {label} | {metrics['class_counts'][label]} | {classification['train_counts'][label]} | {classification['test_counts'][label]} |")
    parts.append(f'''
## 2. Векторизация

Bag of Words представляет сообщение вектором абсолютных частот токенов. TF-IDF снижает вес распространённых по многим документам слов. Использованы сглаженная IDF и L2-нормировка из scikit-learn.
''')
    parts.append(r'''
$$
x_{t,d}=\operatorname{tf}(t,d),\qquad
\operatorname{idf}(t)=\ln\frac{1+N_{train}}{1+\operatorname{df}_{train}(t)}+1,
\qquad w_{t,d}=\frac{x_{t,d}\operatorname{idf}(t)}{\sqrt{\sum_u(x_{u,d}\operatorname{idf}(u))^2}}.
$$

Здесь $\operatorname{tf}(t,d)$ — частота токена в документе, $\operatorname{df}_{train}(t)$ — число обучающих документов с токеном $t$, $N_{train}$ — объём обучения. Для пустого вектора сохраняются нулевые значения.

`CountVectorizer` и `TfidfVectorizer` независимо вызваны через `fit_transform` на Train, затем через `transform` на Test. Словари двух векторизаторов совпали, тестовые документы не участвовали в расчёте IDF.

| Представление | Train (документы × признаки) | Test (документы × признаки) |
|---|---:|---:|''')
    for name in ('bow', 'tfidf'):
        train_shape = ' × '.join(map(str, features[f'{name}_train']))
        test_shape = ' × '.join(map(str, features[f'{name}_test']))
        parts.append(f'| {name.upper()} | {train_shape} | {test_shape} |')
    parts.append(f'''
Размерность одинакова, поскольку обе модели используют одни и те же токены. Отличаются значения признаков. В Test встретилось {features['test_oov_terms']} уникальных токенов вне обучающего словаря, они не получают собственных столбцов.

## 3. Классификация SMS

На TF-IDF обучены Multinomial Naive Bayes со сглаживанием α = 1 и линейный SVM с C = 1. Для компенсации дисбаланса в Naive Bayes использованы веса обучающих наблюдений, в SVM установлен `class_weight='balanced'`. Вес класса c равен $N_{{train}}/(2N_c)$. В эксперименте веса ham и spam составили {classification['class_weights']['ham']:.4f} и {classification['class_weights']['spam']:.4f} соответственно.
''')
    parts.append(r'''
Наивный Байес выбирает класс по логарифму апостериорной вероятности.

$$
\hat c=\arg\max_c\left(\ln P(c)+\sum_t w_t\ln P(t\mid c)\right).
$$

Вероятности токенов оцениваются по взвешенным суммам TF-IDF со сглаживанием. Линейный SVM строит разделяющую гиперплоскость $\mathbf{v}^\top\mathbf{w}+b=0$, минимизируя L2-регуляризацию и взвешенные квадратичные потери отступа.

Для каждого класса независимо вычислены precision, recall и F1.

$$
P_c=\frac{TP_c}{TP_c+FP_c},\quad R_c=\frac{TP_c}{TP_c+FN_c},\quad
F1_c=\frac{2P_cR_c}{P_c+R_c}.
$$

Macro-метрики являются средними соответствующих величин для двух классов, каждый класс имеет одинаковый вес. При нулевом знаменателе используется значение 0. Accuracy приведена дополнительно.

| Модель | Macro Precision | Macro Recall | Macro F1 | Accuracy |
|---|---:|---:|---:|---:|''')
    for name, result in scores.items():
        parts.append(f"| {name} | {result['macro_precision']:.4f} | {result['macro_recall']:.4f} | {result['macro_f1']:.4f} | {result['accuracy']:.4f} |")
    winner = max(scores, key=lambda name: scores[name]['macro_f1'])
    difference = abs(scores['LinearSVC']['macro_f1'] - scores['MultinomialNB']['macro_f1'])
    parts.append(f'''
Из-за дисбаланса классификатор, выбирающий для каждого сообщения класс ham, получил бы Accuracy = {classification['majority_accuracy']:.4f} и полноту spam = 0. Accuracy преимущественно отражает качество распознавания многочисленного класса ham. Macro F1 позволяет учитывать способность модели распознавать оба класса. В данном эксперименте наибольшая Macro F1 у {winner}, разница между моделями составляет {difference:.4f}.

### Матрицы ошибок

![Матрицы ошибок](confusion_matrix.png)

Строки соответствуют истинным меткам, столбцы — предсказаниям. При положительном классе spam ячейка ham → spam означает ложное срабатывание спам-фильтра, spam → ham — пропуск нежелательного сообщения.

| Модель | ham → ham | ham → spam | spam → ham | spam → spam |
|---|---:|---:|---:|---:|''')
    for name, result in scores.items():
        tn, fp = result['confusion_matrix'][0]
        fn, tp = result['confusion_matrix'][1]
        parts.append(f'| {name} | {tn} | {fp} | {fn} | {tp} |')
    parts.append('''
### Качественный анализ ошибок LinearSVC

Интерпретации учитывают текст сообщений, направление ошибки и вклады отдельных признаков в решение модели.
''')
    predictions = load_csv(output / 'predictions.csv')
    by_id = {int(row['id']): row for row in predictions if row['label'] != row['LinearSVC']}
    analyses = []
    for (doc_id, label, predicted), explanation in ERROR_ANALYSIS.items():
        row = by_id.get(doc_id)
        if metrics['dataset_sha256'] == ORIGINAL_SHA256 and row and row['label'] == label and row['LinearSVC'] == predicted:
            analyses.append(f"**SMS {doc_id}, {row['label']} → {row['LinearSVC']}.** «{row['text']}»\n\n{explanation}\n")
    parts.extend(analyses or ['Ручной анализ выполнен на исходной версии корпуса SMS Spam Collection.'])
    parts.append('''
## 4. Инвертированный индекс и поиск BM25

Индекс построен по всему исходному корпусу. Для каждого токена хранится отображение идентификатора документа в частоту токена. В JSON записан список идентификаторов для каждого слова. Частоты хранятся в оперативной памяти и используются при вычислении BM25. Длина документа — число всех токенов. Запрос обрабатывается тем же токенизатором, кандидаты выбираются объединением списков вхождений его уникальных токенов.
''')
    parts.append(r'''
$$
\operatorname{BM25}(d,q)=\sum_{t\in q}\ln\left(1+\frac{N-\operatorname{df}(t)+0.5}{\operatorname{df}(t)+0.5}\right)
\frac{\operatorname{tf}(t,d)(k_1+1)}{\operatorname{tf}(t,d)+k_1(1-b+b|d|/\overline{dl})}.
$$

Здесь $N$ — число документов корпуса, $\operatorname{df}(t)$ — число документов с токеном $t$, $\operatorname{tf}(t,d)$ — его частота в документе, $|d|$ — длина документа, $\overline{dl}$ — средняя длина. IDF положительна, вклад частоты насыщается, длина документа нормируется. При совпадении оценок документы сортируются по идентификатору. Пустой запрос или отсутствие всех токенов в словаре дают пустую выдачу.
''')
    parts.append(f"Параметры $k_1={search['k1']}$, $b={search['b']}$; документов {search['documents']}, уникальных токенов {search['vocabulary']}, средняя длина {search['average_length']:.2f} токена.\n")
    queries = defaultdict(list)
    for row in load_csv(output / 'search_results.csv'):
        queries[row['query']].append(row)
    for query, rows in queries.items():
        parts.append(f'### Запрос `{query}`\n\n| Место | ID | BM25 | Класс | Текст SMS |\n|---:|---:|---:|---|---|')
        for row in rows:
            parts.append(f"| {row['rank']} | {row['id']} | {float(row['score']):.4f} | {row['label']} | {cell(row['text'])} |")
        parts.append('')
    parts.append('''
В результате запроса о денежных призах выше ранжируются сообщения с предложениями выигрыша, а запрос о встрече за ужином возвращает переписку о планах. Запрос об обслуживании клиентов может вернуть рекламные SMS под видом служебных уведомлений. BM25 оценивает лексическое совпадение без использования меток ham/spam. Повторяющиеся сообщения сохраняются в выдаче под разными идентификаторами. Поиск по смысловым синонимам без лексического совпадения ограничен.

## 5. Тематическое моделирование LDA

LDA является алгоритмом без учителя. Для тематического моделирования использован весь корпус. Оставлены буквенные токены длиной от трёх символов, удалены английские стоп-слова scikit-learn, слова с документной частотой меньше 5 и больше 40% корпуса. Словарь ограничен 5000 наиболее частыми токенами. На вход LDA переданы абсолютные частоты слов.
''')
    parts.append(r'''
LDA предполагает, что для документа $d$ вероятности тем $\theta_d$ распределены по Дирихле с параметром $\alpha$, а для темы $k$ вероятности слов $\phi_k$ распределены по Дирихле с параметром $\eta$. Слово генерируется через выбор темы $z$ и затем слова из распределения темы.

$$
\theta_d\sim Dir(\alpha),\quad \phi_k\sim Dir(\eta),\quad z_{d,i}\sim Cat(\theta_d),\quad w_{d,i}\sim Cat(\phi_{z_{d,i}}).
$$

Использован Gensim LdaModel, 10 проходов по корпусу, максимум 50 итераций обновления параметров на документ, симметричные априорные параметры и фиксированный random_state. Каждый вариант K обучен независимо. Для каждого рассчитана когерентность $C_V$ по 10 наиболее вероятным словам темы с окном 110 токенов. $C_V$ использует совместную встречаемость слов, нормированную PMI и косинусную близость векторов контекста. Чем выше значение, тем более согласованы слова тем согласно этой метрике.
''')
    parts.append(f"В тематическом словаре {lda['vocabulary']} токенов. Из {lda['documents']} документов после фильтрации {lda['nonempty_documents']} имеют хотя бы один тематический токен.\n\n| K | $C_V$ |\n|---:|---:|")
    for row in lda['coherence']:
        parts.append(f"| {row['k']} | {row['c_v']:.6f} |")
    parts.append(rf'''
![Зависимость когерентности от числа тем](coherence.png)

Максимальная когерентность {lda['best_c_v']:.6f} получена при K = {lda['best_k']}. Это оптимальное число тем среди рассмотренных вариантов при зафиксированных параметрах и корпусе.

## 6. Интерпретация тем

Слова упорядочены по вероятности $P(w\mid k)$ внутри темы. Названия и описания получены при содержательном анализе наиболее вероятных слов.
''')
    topics = defaultdict(list)
    for row in load_csv(output / 'topics.csv'):
        topics[int(row['topic'])].append(row)
    for number, rows in topics.items():
        key = tuple(row['word'] for row in rows)
        name, description = TOPIC_ANALYSIS.get(key, ('', ''))
        title = f'Тема {number}. {name}' if name else f'Тема {number}'
        words = ', '.join(f"{row['word']} ({float(row['weight']):.4f})" for row in rows)
        parts.append(f'### {title}\n\n{words}\n\n{description}\n')
    parts.append(f'''
## 7. Заключение

Bag of Words и TF-IDF дали одинаковую размерность признакового пространства. При обучении с балансировкой классов наибольшее значение Macro F1 составило {scores[winner]['macro_f1']:.4f} ({winner}). Инвертированный индекс позволяет ранжировать документы BM25 по совпадениям токенов запроса. Для LDA эксперимент с несколькими значениями K привёл к выбору {lda['best_k']} тем. Короткие SMS дают ограниченный контекст для тематической модели, поэтому некоторые темы могут пересекаться по лексике и объединять разные коммуникативные ситуации.
''')
    (output / 'REPORT.md').write_text('\n'.join(parts).strip() + '\n', encoding='utf-8')


if __name__ == '__main__':
    generate_report(Path(__file__).resolve().parent / 'outputs')
