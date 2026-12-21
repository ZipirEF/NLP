import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from report import generate_report


BASE = Path(__file__).resolve().parent
LABELS = ['ham', 'spam']
SEED = 42
QUERIES = ['free prize cash claim', 'meet dinner tonight', 'call customer service']
TOPIC_COUNTS = range(2, 11)
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
DATA_URL = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'


@dataclass(frozen=True)
class Document:
    id: int
    label: str
    text: str


def tokenize(text):
    return TOKEN_PATTERN.findall(text.casefold().replace('’', "'"))


def load_documents(path):
    if not path.exists() and path == BASE / 'data' / 'SMSSpamCollection':
        with urlopen(DATA_URL, timeout=60) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read('SMSSpamCollection'))
    documents = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        label, text = line.split('\t', 1)
        if label not in LABELS or not text.strip():
            raise ValueError(f'Некорректная запись в строке {number}')
        documents.append(Document(number, label, text))
    if not documents:
        raise ValueError('Корпус пуст')
    return documents


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def save_csv(path, rows, fieldnames=None):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_split(documents):
    unique = {}
    for document in documents:
        key = tuple(tokenize(document.text))
        if key in unique and unique[key].label != document.label:
            raise ValueError('Одинаковые последовательности токенов имеют разные метки')
        unique.setdefault(key, document)
    train, test = train_test_split(
        list(unique.values()), test_size=0.2, random_state=SEED,
        stratify=[doc.label for doc in unique.values()],
    )
    return train, test


def classify(train, test, output):
    train_texts = [doc.text for doc in train]
    test_texts = [doc.text for doc in test]
    y_train = [doc.label for doc in train]
    y_test = [doc.label for doc in test]
    bow = CountVectorizer(analyzer=tokenize)
    tfidf = TfidfVectorizer(analyzer=tokenize)
    bow_train, bow_test = bow.fit_transform(train_texts), bow.transform(test_texts)
    tfidf_train, tfidf_test = tfidf.fit_transform(train_texts), tfidf.transform(test_texts)
    assert bow.vocabulary_ == tfidf.vocabulary_
    features = {
        'bow_train': list(bow_train.shape), 'bow_test': list(bow_test.shape),
        'tfidf_train': list(tfidf_train.shape), 'tfidf_test': list(tfidf_test.shape),
        'test_oov_terms': len(set(word for text in test_texts for word in tokenize(text)) - bow.vocabulary_.keys()),
    }
    models = {
        'MultinomialNB': MultinomialNB(alpha=1.0),
        'LinearSVC': LinearSVC(C=1.0, class_weight='balanced', random_state=SEED),
    }
    weights = compute_sample_weight('balanced', y_train)
    models['MultinomialNB'].fit(tfidf_train, y_train, sample_weight=weights)
    models['LinearSVC'].fit(tfidf_train, y_train)
    predictions = [{'id': doc.id, 'label': doc.label, 'text': doc.text} for doc in test]
    scores = {}
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    for (name, model), axis in zip(models.items(), axes):
        predicted = model.predict(tfidf_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predicted, labels=LABELS, average='macro', zero_division=0,
        )
        matrix = confusion_matrix(y_test, predicted, labels=LABELS)
        scores[name] = {
            'macro_precision': float(precision), 'macro_recall': float(recall),
            'macro_f1': float(f1), 'accuracy': float(accuracy_score(y_test, predicted)),
            'confusion_matrix': matrix.tolist(),
        }
        for row, label in zip(predictions, predicted):
            row[name] = label
        ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
            ax=axis, colorbar=False, cmap='Blues', values_format='d',
        )
        axis.set(title=name, xlabel='Предсказанный класс', ylabel='Истинный класс')
    figure.savefig(output / 'confusion_matrix.png', dpi=170)
    plt.close(figure)
    save_csv(output / 'predictions.csv', sorted(predictions, key=lambda row: row['id']))
    save_json(output / 'split_ids.json', {'train': [d.id for d in train], 'test': [d.id for d in test]})
    class_counts = Counter(y_train)
    return {
        'features': features, 'scores': scores,
        'train_counts': dict(class_counts), 'test_counts': dict(Counter(y_test)),
        'class_weights': {label: len(train) / (len(LABELS) * class_counts[label]) for label in LABELS},
        'majority_accuracy': max(Counter(y_test).values()) / len(test),
    }


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = {doc.id: doc for doc in documents}
        self.k1 = k1
        self.b = b
        self.index = defaultdict(dict)
        self.lengths = {}
        for doc in documents:
            counts = Counter(tokenize(doc.text))
            self.lengths[doc.id] = sum(counts.values())
            for word, frequency in counts.items():
                self.index[word][doc.id] = frequency
        self.average_length = sum(self.lengths.values()) / len(documents) if documents else 0

    def search(self, query, top_k=5):
        if top_k <= 0 or not self.average_length:
            return []
        scores = defaultdict(float)
        for word in sorted(set(tokenize(query))):
            postings = self.index.get(word, {})
            df = len(postings)
            idf = math.log1p((len(self.documents) - df + 0.5) / (df + 0.5))
            for doc_id, frequency in postings.items():
                normalizer = 1 - self.b + self.b * self.lengths[doc_id] / self.average_length
                scores[doc_id] += idf * frequency * (self.k1 + 1) / (frequency + self.k1 * normalizer)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [(self.documents[doc_id], score) for doc_id, score in ordered]


def search_experiment(engine, output):
    save_json(output / 'inverted_index.json', {
        word: sorted(postings) for word, postings in sorted(engine.index.items())
    })
    rows = []
    for query in QUERIES:
        for rank, (doc, score) in enumerate(engine.search(query), 1):
            rows.append({'query': query, 'rank': rank, 'id': doc.id,
                         'score': score, 'label': doc.label, 'text': doc.text})
    save_csv(output / 'search_results.csv', rows, ['query', 'rank', 'id', 'score', 'label', 'text'])
    return {'documents': len(engine.documents), 'vocabulary': len(engine.index),
            'average_length': engine.average_length, 'k1': engine.k1, 'b': engine.b}


def topic_experiment(documents, output):
    texts = [[word for word in tokenize(doc.text)
              if word.isalpha() and len(word) >= 3 and word not in ENGLISH_STOP_WORDS]
             for doc in documents]
    dictionary = Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.4, keep_n=5000)
    texts = [[word for word in text if word in dictionary.token2id] for text in texts]
    corpus = [dictionary.doc2bow(text) for text in texts]
    coherence_scores = []
    best_model, best_score = None, -math.inf
    for k in TOPIC_COUNTS:
        model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=k,
                         random_state=SEED, passes=10, iterations=50,
                         alpha='symmetric', eta='symmetric', eval_every=None)
        coherence = CoherenceModel(model=model, texts=texts, dictionary=dictionary,
                                   coherence='c_v', topn=10, window_size=110, processes=1)
        score = float(coherence.get_coherence())
        coherence_scores.append({'k': k, 'c_v': score})
        print(f'[LDA] K={k}: C_V={score:.6f}', flush=True)
        if score > best_score:
            best_model, best_score = model, score
    topics = []
    for topic_id in range(best_model.num_topics):
        for rank, (word, weight) in enumerate(best_model.show_topic(topic_id, topn=10), 1):
            topics.append({'topic': topic_id + 1, 'rank': rank, 'word': word, 'weight': float(weight)})
    save_csv(output / 'topics.csv', topics)
    save_csv(output / 'coherence.csv', coherence_scores)
    figure, axis = plt.subplots(figsize=(7, 4), layout='constrained')
    axis.plot([row['k'] for row in coherence_scores], [row['c_v'] for row in coherence_scores], 'o-')
    axis.scatter(best_model.num_topics, best_score, color='tab:red', zorder=3,
                 label=f'Максимум: K = {best_model.num_topics}')
    axis.set(xlabel='Количество тем K', ylabel='Когерентность Cᵥ', title='Выбор числа тем LDA',
             xticks=list(TOPIC_COUNTS))
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(output / 'coherence.png', dpi=170)
    plt.close(figure)
    return {'documents': len(corpus), 'nonempty_documents': sum(bool(bow) for bow in corpus),
            'vocabulary': len(dictionary), 'best_k': best_model.num_topics,
            'best_c_v': best_score, 'coherence': coherence_scores}


def main():
    parser = argparse.ArgumentParser(description='ЛР №3. Классические методы NLP')
    parser.add_argument('--dataset', type=Path, default=BASE / 'data' / 'SMSSpamCollection')
    parser.add_argument('--output', type=Path, default=BASE / 'outputs')
    parser.add_argument('--query', help='Выполнить поиск по произвольному запросу')
    args = parser.parse_args()
    documents = load_documents(args.dataset)
    if args.query is not None:
        matches = BM25(documents).search(args.query)
        if not matches:
            print('Совпадений нет')
        for rank, (doc, score) in enumerate(matches, 1):
            print(f'{rank}. [{doc.id}, {doc.label}] {score:.6f} — {doc.text}')
        return
    args.output.mkdir(parents=True, exist_ok=True)
    train, test = prepare_split(documents)
    results = {
        'dataset_sha256': hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        'seed': SEED, 'documents': len(documents),
        'class_counts': dict(Counter(doc.label for doc in documents)),
        'exact_unique': len({doc.text for doc in documents}),
        'classification_documents': len(train) + len(test),
    }
    print(f'[Данные] {len(documents)} сообщений; Train={len(train)}, Test={len(test)}', flush=True)
    results['classification'] = classify(train, test, args.output)
    for name, score in results['classification']['scores'].items():
        print(f"[{name}] Macro F1={score['macro_f1']:.6f}", flush=True)
    results['search'] = search_experiment(BM25(documents), args.output)
    print(f"[BM25] {results['search']['vocabulary']} слов; {len(QUERIES)} запроса", flush=True)
    results['lda'] = topic_experiment(documents, args.output)
    save_json(args.output / 'metrics.json', results)
    generate_report(args.output)
    print(f'[Результаты] {args.output}', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
