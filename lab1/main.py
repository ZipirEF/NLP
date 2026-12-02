from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import html
import hashlib
import json
import math
from pathlib import Path
import random
import re
import unicodedata
from urllib.request import urlopen
import zipfile
from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

BOS, EOS, UNK = '<s>', '</s>', '[UNK]'
PLACEHOLDERS = ('[URL]', '[EMAIL]', '[PHONE]', '[MONEY]', '[NUM]', '[USER]', '[EMOJI]', '[EMOTICON]')
SPECIALS = frozenset((BOS, EOS, UNK, *PLACEHOLDERS))
UCI_URL = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
BASE = Path(__file__).resolve().parent

RULES = {
    'html_tags': re.compile(r'</?[A-Za-z][^>]*>'),
    'url': re.compile(r'(?i)\b(?:https?://|www\.)[^\s<>]+'),
    'email': re.compile(r'(?i)\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b'),
    'phone': re.compile(r'(?<!\w)(?:\+?\d[\d\s().\-]{7,}\d)(?!\w)'),
    'money': re.compile(r'(?i)(?:[$£€]\s*\d+(?:[.,]\d+)*|\b\d+(?:[.,]\d+)?\s*(?:usd|gbp|eur|dollars?|pounds?)\b)'),
    'mention': re.compile(r'(?<!\w)@[A-Za-z0-9_]{2,}'),
    'emoji': re.compile(r'[\U0001F300-\U0001FAFF\U00002600-\U000027BF]'),
    # Для текстовых смайликов отдельное правило, часть адреса :// не должна совпадать.
    'text_emoticon': re.compile(
        r"(?:[:;=][-^']?(?:\)+|\(+|[dDpPoO](?![A-Za-z])|[/\\|](?![/\\]))"
        r"|(?<![A-Za-z])[xX][dD](?![A-Za-z])|<3)"
    ),
    'number': re.compile(r'(?<!\w)\d+(?:[.,:/-]\d+)*(?!\w)'),
}
TOKEN_PATTERN = re.compile(
    r'\[(?:url|email|phone|money|num|user|emoji|emoticon)\]'
    r"|[a-z]+(?:['-][a-z]+)*"
    r'|[а-яё]+(?:-[а-яё]+)*'
    r'|[0-9]+', re.IGNORECASE,
)
RAW_WORDS = re.compile(r"(?u)\b\w+(?:['-]\w+)*\b")
BM_WORD = re.compile(r'^[a-z]{4,18}$')


def dump_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def download_uci(target: Path) -> Path:
    if target.exists() and target.stat().st_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f'[DATA] Загрузка UCI: {UCI_URL}')
    try:
        with urlopen(UCI_URL, timeout=60) as response:
            archive_bytes = response.read()
        with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
            payload = archive.read('SMSSpamCollection')
    except Exception as exc:
        raise RuntimeError(
            'Не удалось скачать корпус. Скачайте ZIP с официальной страницы UCI, '
            'достаньте SMSSpamCollection и положите файл в data/SMSSpamCollection. '
            f'Исходная ошибка: {exc}'
        ) from exc
    target.write_bytes(payload)
    return target


def load_dataset(path: str, text_column: str, label_column: str) -> pd.DataFrame:
    if path == 'uci':
        source = download_uci(BASE / 'data' / 'SMSSpamCollection')
    else:
        source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f'Нет датасета: {source}')
    if source.name == 'SMSSpamCollection' or path == 'uci':
        records = []
        try:
            raw = source.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            raw = source.read_text(encoding='latin-1')
        for lineno, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            if '\t' not in line:
                raise ValueError(f'Строка {lineno} без разделителя TAB')
            label, message = line.split('\t', 1)
            records.append((label.strip(), message))
        df = pd.DataFrame(records, columns=['label', 'text'])
    else:
        df = pd.read_csv(source, encoding='utf-8-sig')
        if text_column not in df or label_column not in df:
            raise KeyError(f'Нужны колонки {text_column!r} и {label_column!r}; есть {list(df.columns)}')
        df = df.rename(columns={text_column: 'text', label_column: 'label'})[['label', 'text']]
    df = df.dropna(subset=['text', 'label']).copy()
    df['text'] = df['text'].astype(str)
    df['label'] = df['label'].astype(str).str.strip()
    df = df.loc[df['text'].str.strip().ne('') & df['label'].ne('')].copy()
    # Одинаковые исходные сообщения убираем до разбиения на выборки.
    duplicates = int(df.duplicated(subset=['text']).sum())
    conflicts = int(df.groupby('text')['label'].nunique().gt(1).sum())
    if conflicts:
        raise ValueError(f'У {conflicts} идентичных текстов несовпадающие классы; требуется ручная проверка')
    df = df.drop_duplicates(subset=['text']).reset_index(drop=True)
    df['document_id'] = df['text'].map(lambda t: hashlib.sha256(t.encode('utf-8')).hexdigest()[:20])
    if df['label'].nunique() < 2 or df['label'].value_counts().min() < 2:
        raise ValueError('Для стратификации нужны хотя бы 2 класса и минимум 2 документа в каждом')
    df.attrs['removed_exact_duplicates'] = duplicates
    df.attrs['source_path'] = str(source)
    return df


def noise_audit(texts: list[str]) -> dict:
    report = {}
    for name, rule in RULES.items():
        examples = []
        matched_docs = 0
        occurrences = 0
        for i, value in enumerate(texts):
            found = rule.findall(value)
            if found:
                matched_docs += 1
                occurrences += len(found)
                if len(examples) < 3:
                    examples.append({'train_row': i, 'fragment': str(found[0])[:90]})
        report[name] = {'documents': matched_docs, 'occurrences': occurrences, 'examples': examples}
    return report


def clean_tokens(text: str) -> list[str]:
    value = unicodedata.normalize('NFKC', html.unescape(str(text)))
    value = RULES['html_tags'].sub(' ', value)
    for name, marker in [
        ('url', '[URL]'), ('email', '[EMAIL]'), ('phone', '[PHONE]'),
        ('money', '[MONEY]'), ('mention', '[USER]'),
        ('text_emoticon', '[EMOTICON]'), ('emoji', '[EMOJI]'), ('number', '[NUM]'),
    ]:
        value = RULES[name].sub(f' {marker} ', value)
    tokens = TOKEN_PATTERN.findall(value.casefold())
    return [token.upper() if token.startswith('[') and token.endswith(']') else token
            for token in tokens]


def with_markers(tokens: list[str]) -> list[str]:
    return [BOS, *tokens, EOS]


def raw_train_eda(train: pd.DataFrame, out: Path) -> tuple[dict, dict]:
    out.mkdir(parents=True, exist_ok=True)
    texts = train['text'].tolist()
    lengths_words = [len(RAW_WORDS.findall(text)) for text in texts]
    lengths_chars = [len(text) for text in texts]
    stopwords = Counter(
        word.casefold()
        for text in texts
        for word in RAW_WORDS.findall(text)
        if word.casefold() in ENGLISH_STOP_WORDS
    )
    train_eda = {
        'documents': len(train),
        'class_distribution': {str(k): int(v) for k, v in train['label'].value_counts().items()},
        'mean_words': float(np.mean(lengths_words)),
        'median_words': float(np.median(lengths_words)),
        'mean_chars': float(np.mean(lengths_chars)),
        'median_chars': float(np.median(lengths_chars)),
        'top30_stopwords': [{'word': w, 'frequency': int(n)} for w, n in stopwords.most_common(30)],
    }
    audit = noise_audit(texts)
    dump_json(out / 'train_eda.json', train_eda)
    dump_json(out / 'train_noise.json', audit)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, numbers, unit in zip(axs, [lengths_words, lengths_chars], ['словах', 'символах']):
        ax.hist(numbers, bins=35, edgecolor='white')
        ax.set(title=f'Длина SMS в {unit} (Train)', xlabel=f'Длина в {unit}', ylabel='Число документов')
        ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'train_text_lengths.png', dpi=170)
    plt.close(fig)
    top = stopwords.most_common(30)
    fig, ax = plt.subplots(figsize=(11, 8))
    if top:
        ax.barh([w for w, _ in reversed(top)], [n for _, n in reversed(top)])
    ax.set(title='Топ-30 стоп-слов в исходном Train', xlabel='Частота', ylabel='Стоп-слово')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'train_stopwords_top30.png', dpi=170)
    plt.close(fig)
    return train_eda, audit


def ensure_nltk_data() -> None:
    required = [
        ('corpora/wordnet', 'wordnet'),
        ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng'),
    ]
    missing = []
    for resource, key in required:
        try:
            nltk.data.find(resource)
        except LookupError:
            try:
                nltk.data.find(resource + '.zip')
            except LookupError:
                missing.append(key)
    if missing:
        raise RuntimeError('Для настоящей лемматизации необходимы ресурсы NLTK: ' + ', '.join(missing)
                           + '. Установите командой: python -m nltk.downloader wordnet '
                           'averaged_perceptron_tagger_eng')


def wordnet_pos(tag: str) -> str:
    if tag.startswith('J'):
        return 'a'
    if tag.startswith('V'):
        return 'v'
    if tag.startswith('R'):
        return 'r'
    return 'n'


def normalize_comparison(train_token_lists: list[list[str]], out: Path) -> dict:
    ensure_nltk_data()
    stemmer = SnowballStemmer('english')
    lemmatizer = WordNetLemmatizer()
    unique_before, stemmed, lemmatized = set(), set(), set()
    examples = []
    for tokens in train_token_lists:
        word_indexes = [i for i, t in enumerate(tokens) if t not in SPECIALS]
        words = [tokens[i] for i in word_indexes]
        tags = nltk.pos_tag(words) if words else []
        for word, (_, pos) in zip(words, tags):
            stem = stemmer.stem(word)
            lemma = lemmatizer.lemmatize(word, wordnet_pos(pos))
            unique_before.add(word)
            stemmed.add(stem)
            lemmatized.add(lemma)
            if word != stem or word != lemma:
                if len(examples) < 25:
                    examples.append({'word': word, 'stem': stem, 'lemma': lemma})
    result = {
        'raw_vocabulary': len(unique_before),
        'stem_vocabulary': len(stemmed),
        'lemma_vocabulary': len(lemmatized),
        'stem_reduction_pct': round(100 * (1 - len(stemmed) / max(1, len(unique_before))), 2),
        'lemma_reduction_pct': round(100 * (1 - len(lemmatized) / max(1, len(unique_before))), 2),
        'examples': examples,
        'method': 'SnowballStemmer(english) vs WordNetLemmatizer + nltk.pos_tag',
    }
    dump_json(out / 'normalization.json', result)
    return result


def levenshtein(a: str, b: str, max_distance: int | None = None) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    if max_distance is not None and len(a) - len(b) > max_distance:
        return max_distance + 1
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, 1):
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + (ch_a != ch_b),
            )
        if max_distance is not None and min(curr) > max_distance:
            return max_distance + 1
        prev = curr
    return prev[-1]


def deletion_keys(word: str, max_del: int = 2) -> set[str]:
    keys = {word}
    frontier = {word}
    for _ in range(max_del):
        frontier = {s[:i] + s[i+1:] for s in frontier for i in range(len(s))}
        keys |= frontier
    return keys


def typo_candidates(train_token_lists: list[list[str]], out: Path, limit: int = 3000) -> list[dict]:
    counts = Counter(t for doc in train_token_lists for t in doc if BM_WORD.fullmatch(t))
    words = [w for w, _ in counts.most_common(limit)]
    idx = defaultdict(list)
    for word in words:
        for signature in deletion_keys(word):
            idx[signature].append(word)

    pairs = set()
    for group in idx.values():
        if len(group) > 160:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a != b and abs(len(a) - len(b)) <= 2:
                    pairs.add((a, b) if a < b else (b, a))

    def wordform_category(a: str, b: str) -> str | None:
        shorter, longer = sorted((a, b), key=len)
        if (longer in (shorter + 's', shorter + 'es')
                or (shorter.endswith('y') and longer == shorter[:-1] + 'ies')):
            return 'разные словоформы (-s/-es)'
        if longer == shorter + 'ed':
            return 'разные словоформы (-ed)'
        if longer == shorter + 'ing' or (shorter.endswith('e') and longer == shorter[:-1] + 'ing'):
            return 'разные словоформы (-ing)'
        return None

    def changed_one_repeated_letter(a: str, b: str) -> bool:
        def groups(word: str) -> list[tuple[str, int]]:
            return [(match.group(0)[0], len(match.group(0)))
                    for match in re.finditer(r'(.)\1*', word)]
        x, y = groups(a), groups(b)
        return (len(x) == len(y)
                and all(c1 == c2 for (c1, _), (c2, _) in zip(x, y))
                and sum(n1 != n2 for (_, n1), (_, n2) in zip(x, y)) == 1)

    def classify(common: str, rare: str, distance: int) -> tuple[str, int] | None:
        wordform = wordform_category(common, rare)
        if wordform and common not in ENGLISH_STOP_WORDS:
            return wordform, 2
        if counts[common] < 10 or counts[common] < 4 * counts[rare]:
            return None
        if distance <= 2 and changed_one_repeated_letter(common, rare):
            return 'возможная опечатка (повтор буквы)', 5
        if (distance == 1 and not any(ch in 'aeiou' for ch in rare)
                and any(ch in 'aeiou' for ch in common)):
            return 'возможная опечатка (пропуск/замена)', (5 if len(common) == len(rare) + 1 else 4)
        if common.endswith('ing') and rare == common[:-1]:
            return 'разговорное сокращение', 4
        if distance == 1 and abs(len(common) - len(rare)) == 1 and counts[rare] <= 20:
            return 'возможная опечатка (вставка/пропуск)', 1
        return None

    buckets = defaultdict(list)
    for a, b in pairs:
        distance = levenshtein(a, b, max_distance=2)
        if distance not in (1, 2):
            continue
        common, rare = sorted((a, b), key=lambda w: (-counts[w], w))
        found = classify(common, rare, distance)
        if found is None:
            continue
        category, quality = found
        row = {
            'word_1': common, 'frequency_1': counts[common],
            'word_2': rare, 'frequency_2': counts[rare],
            'levenshtein': distance, 'category': category,
            'note': 'Автоматический кандидат: классификация эвристическая',
        }
        buckets[category].append((quality, counts[common], -counts[rare], -distance, row))

    for category, group in buckets.items():
        if category == 'возможная опечатка (пропуск/замена)':
            group.sort(key=lambda x: (-x[0], x[2], -x[1], x[4]['word_1'], x[4]['word_2']))
        else:
            group.sort(key=lambda x: (-x[0], -x[1], -x[2], -x[3], x[4]['word_1'], x[4]['word_2']))

    chosen = []
    used_words = set()

    def add_diverse(items: list[tuple], count: int) -> None:
        added = 0
        for *_, row in items:
            if added >= count or len(chosen) >= 10:
                break
            a, b = row['word_1'], row['word_2']
            if a in used_words or b in used_words:
                continue
            chosen.append(row)
            used_words.update((a, b))
            added += 1

    quotas = [
        ('возможная опечатка (повтор буквы)', 2),
        ('возможная опечатка (пропуск/замена)', 2),
        ('разговорное сокращение', 1),
        ('возможная опечатка (вставка/пропуск)', 1),
        ('разные словоформы (-s/-es)', 2),
        ('разные словоформы (-ed)', 2),
    ]
    for category, quota in quotas:
        add_diverse(buckets[category], quota)
    if len(chosen) < 10:
        remainder = sorted(
            [row for group in buckets.values() for row in group],
            key=lambda x: (-x[0], -x[1], -x[2], -x[3], x[4]['word_1'], x[4]['word_2'])
        )
        add_diverse(remainder, 10 - len(chosen))

    dump_json(out / 'levenshtein_top10.json', chosen)
    return chosen


class NGramLM:
    def __init__(self, n: int = 3, min_freq: int = 2, alpha: float = 0.1, lambda2: float = .55, lambda3: float = .7):
        if n not in (2, 3):
            raise ValueError('n должен быть 2 или 3')
        if not 0 < alpha or not 0 < lambda2 <= 1 or not 0 < lambda3 <= 1:
            raise ValueError('Нужны alpha > 0, lambda2/lambda3 в (0,1]')
        self.n, self.min_freq = n, min_freq
        self.alpha, self.lambda2, self.lambda3 = alpha, lambda2, lambda3
        self.vocab: set[str] = set()
        self.cont = {k: defaultdict(Counter) for k in range(1, n + 1)}
        self.total = {k: Counter() for k in range(1, n + 1)}

    def fit(self, documents: list[list[str]]) -> 'NGramLM':
        counts = Counter(w for doc in documents for w in doc if w not in (BOS, EOS))
        self.vocab = {w for w, c in counts.items() if c >= self.min_freq or w in SPECIALS}
        self.vocab.update([UNK, EOS, *PLACEHOLDERS])
        for doc in documents:
            tokens = self.prepare(doc)
            for i in range(self.n - 1, len(tokens)):
                token = tokens[i]
                for k in range(1, self.n + 1):
                    context = tuple(tokens[i-k+1:i]) if k > 1 else ()
                    self.cont[k][context][token] += 1
                    self.total[k][context] += 1
        return self

    def prepare(self, document: list[str]) -> list[str]:
        body = [t if t in self.vocab else UNK for t in document if t not in (BOS, EOS)]
        return [BOS] * (self.n - 1) + body + [EOS]

    def prob(self, token: str, context: tuple[str, ...], method: str = 'add_alpha') -> float:
        if token not in self.vocab:
            token = UNK
        context = tuple(context[-(self.n - 1):])
        k = len(context) + 1
        counter = self.cont[k].get(context)
        numerator = counter.get(token, 0) if counter is not None else 0
        denominator = self.total[k].get(context, 0)
        if method == 'none':
            return numerator / denominator if denominator else 0.0
        if method == 'add_alpha':
            return (numerator + self.alpha) / (denominator + self.alpha * len(self.vocab))
        if method == 'jm':
            unigram = self.cont[1].get((), Counter())
            base = (unigram.get(token, 0) + self.alpha) / (self.total[1].get((), 0) + self.alpha * len(self.vocab))
            for level in range(2, k + 1):
                ctx = context[-(level - 1):]
                denom = self.total[level].get(ctx, 0)
                if denom:
                    weight = self.lambda2 if level == 2 else self.lambda3
                    count = self.cont[level][ctx].get(token, 0)
                    base = weight * count / denom + (1 - weight) * base
            return base
        raise ValueError(f'Неизвестный метод: {method}')

    def perplexity(self, documents: list[list[str]], method: str) -> dict:
        loglik = 0.0
        events, zeros, unknowns = 0, 0, 0
        for doc in documents:
            tokens = self.prepare(doc)
            unknowns += sum(t == UNK for t in tokens[self.n - 1:-1])
            for i in range(self.n - 1, len(tokens)):
                token = tokens[i]
                context = tuple(tokens[i-self.n+1:i])
                probability = self.prob(token, context, method)
                if probability <= 0:
                    zeros += 1
                else:
                    loglik += math.log(probability)
                events += 1
        return {
            'perplexity': None if zeros else math.exp(-loglik / events),
            'perplexity_display': 'inf' if zeros else f'{math.exp(-loglik / events):.4f}',
            'zero_probability_events': zeros,
            'prediction_events': events,
            'test_unk_tokens': unknowns,
            'test_unk_share': unknowns / max(1, events),
            'mean_log_likelihood': None if zeros else loglik / events,
            'log_likelihood': None if zeros else loglik,
            'smoothing': method,
        }

    def _draw_counter(self, counter: Counter, rnd: random.Random) -> str:
        values = list(counter)
        weights = [counter[w] for w in values]
        return rnd.choices(values, weights=weights, k=1)[0]

    def _draw_unigram_alpha(self, rnd: random.Random) -> str:
        observed = self.total[1][()]
        p_observed = observed / (observed + self.alpha * len(self.vocab))
        if rnd.random() < p_observed and observed > 0:
            return self._draw_counter(self.cont[1][()], rnd)
        return rnd.choice(sorted(self.vocab))

    def sample_next(self, context: tuple[str, ...], rnd: random.Random, method: str = 'jm') -> str:
        context = tuple(context[-(self.n - 1):])
        if method == 'none':
            seen = self.cont[len(context) + 1].get(context, Counter())
            return self._draw_counter(seen, rnd) if seen else EOS
        if method == 'add_alpha':
            k = len(context) + 1
            denom = self.total[k].get(context, 0)
            p_seen = denom / (denom + self.alpha * len(self.vocab))
            if denom and rnd.random() < p_seen:
                return self._draw_counter(self.cont[k][context], rnd)
            return rnd.choice(sorted(self.vocab))
        if method == 'jm':
            for k in range(len(context) + 1, 1, -1):
                ctx = context[-(k - 1):]
                if self.total[k].get(ctx, 0):
                    lam = self.lambda2 if k == 2 else self.lambda3
                    if rnd.random() < lam:
                        return self._draw_counter(self.cont[k][ctx], rnd)
            return self._draw_unigram_alpha(rnd)
        raise ValueError(method)

    def generate(self, rnd: random.Random, max_tokens: int = 30, method: str = 'jm') -> dict:
        if max_tokens <= 0:
            raise ValueError('max_tokens должен быть положительным')
        tokens = [BOS] * (self.n - 1)
        terminated = False
        for _ in range(max_tokens):
            token = self.sample_next(tuple(tokens[-(self.n - 1):]), rnd, method=method)
            if token == EOS:
                terminated = True
                break
            tokens.append(token)
        visible = [BOS, *tokens[self.n-1:]]
        if terminated:
            visible.append(EOS)
        return {'tokens': visible, 'text': ' '.join(visible), 'terminated_by_eos': terminated}

    def stats(self) -> dict:
        return {
            'n': self.n, 'vocab_size_with_specials': len(self.vocab),
            'rare_threshold_min_freq': self.min_freq,
            'ngrams_distinct': {str(k): sum(len(v) for v in self.cont[k].values()) for k in self.cont},
            'contexts_distinct': {str(k): len(self.cont[k]) for k in self.cont},
            'alpha': self.alpha, 'lambda2': self.lambda2, 'lambda3': self.lambda3,
        }


def fmt_number(value: int | float, digits: int = 0) -> str:
    return f'{value:,.{digits}f}'.replace(',', ' ').replace('.', ',')


def generation_observation(sample: dict) -> str:
    words = [w for w in sample['tokens'] if w not in (BOS, EOS)]
    unknowns = words.count(UNK)
    markers = [w for w in words if w in PLACEHOLDERS and w != UNK]
    repeated = [a for a, b in zip(words, words[1:]) if a == b]

    if not sample['terminated_by_eos']:
        result = ('Сообщение дошло до ограничения длины и осталось незавершённым. ' 
                  'В нём встречаются отдельные понятные фразы, но общая мысль теряется.')
    elif words and words[0] == UNK:
        result = ('Фраза начинается с неизвестного токена. После него видны знакомые обороты из SMS, ' 
                  'но они не складываются в последовательный рассказ.')
    elif repeated:
        result = ('В сообщении есть повторы, а связь между частями предложения слабая. ' 
                  'Отдельные фрагменты понятны, но смысл в целом теряется.')
    elif len(words) < 10:
        result = ('Короткая последовательность, которая похожа на переписку, но теряется смысловая нагрузка.')
    elif len(words) > 20:
        result = ('Есть фрагменты, похожие на обычную переписку, но на такой длине заметны '
                  'резкие переходы между сочетаниями слов. Цельного сообщения не получается.')
    else:
        result = ('Некоторые сочетания выглядят естественно для SMS, но общая грамматика '
                  'и смысловая завершённость остаются слабыми.')

    observations = []
    if unknowns:
        observations.append(f'Неизвестных токенов `[UNK]`: {unknowns}.')
    if markers:
        readable = ', '.join(f'`{item}`' for item in dict.fromkeys(markers))
        observations.append(f'Есть технические маркеры: {readable}.')
    if repeated:
        observations.append(f'Подряд повторяется слово `{repeated[0]}`.')
    return ' '.join([result, *observations])


def markdown_report(stats: dict, out: Path) -> None:
    eda = stats['train_eda']
    noise = stats['noise']
    norms = stats['normalization']
    model = stats['model']
    perplexity = stats['perplexity']
    generated = stats['generated']

    total = stats['total_documents']
    train_count = stats['train_documents']
    test_count = stats['test_documents']
    removed = stats['removed_duplicates']
    train_share = 100 * train_count / total
    top_stopwords = ', '.join(f"`{item['word']}`" for item in eda['top30_stopwords'][:5])
    source = Path(str(stats['dataset']).replace('\\', '/')).name
    is_sms = source == 'SMSSpamCollection'
    corpus_name = 'датасет SMS Spam Collection' if is_sms else f'корпус `{source}`'

    blocks = []
    blocks.append(f"""# Лабораторная работа №1

## Исходные данные

Для эксперимента я взял {corpus_name}. В нём есть тексты сообщений и метки классов;
в этой работе метки использовались только для стратифицированного разбиения, а не для генерации.
Перед разделением убрал точные повторы текста — всего **{fmt_number(removed)}**.
Так одинаковые исходные сообщения не попадают одновременно в обучение и тест.

После удаления повторов число документов составило **{fmt_number(total)}**. Из них
**{fmt_number(train_count)} ({fmt_number(train_share, 1)}%)** попали в Train,
а **{fmt_number(test_count)}** — в Test. Разбиение выполнено с `seed={stats['seed']}`
и сохранением долей классов.

Все описательные статистики ниже рассчитаны **только на Train**. В среднем сообщение
содержит **{fmt_number(eda['mean_words'], 2)} слова** и
**{fmt_number(eda['mean_chars'], 2)} символа**. В Train классы распределились так:
{', '.join(f'`{label}` — {fmt_number(count)}' for label, count in eda['class_distribution'].items())}.

![Распределение длины сообщений](train_text_lengths.png)

![30 самых частых стоп-слов](train_stopwords_top30.png)

Чаще всего среди стоп-слов встречались {top_stopwords}. Я посчитал их частоты,
но не удалял стоп-слова при обучении языковой модели: короткие служебные слова
влияют на порядок и естественность фраз.
""")

    noise_names = {
        'html_tags': 'HTML-подобные конструкции',
        'url': 'Ссылки', 'email': 'Электронная почта',
        'phone': 'Телефонные номера', 'money': 'Денежные суммы',
        'mention': 'Упоминания пользователей', 'emoji': 'Unicode-эмодзи',
        'text_emoticon': 'Текстовые смайлики', 'number': 'Числа',
    }
    noise_lines = ['| Что искал | Сообщений | Совпадений | Пример из Train |',
                   '|---|---:|---:|---|']
    for key, details in noise.items():
        examples = details.get('examples', [])
        example = examples[0]['fragment'] if examples else '—'
        example = str(example).replace('`', "'").replace('|', r'\|')
        example = f'`{example}`' if examples else '—'
        noise_lines.append(
            f"| {noise_names.get(key, key)} | {fmt_number(details['documents'])} "
            f"| {fmt_number(details['occurrences'])} | {example} |"
        )
    has_false_html = any(x['fragment'].lower().startswith('<fone')
                         for x in noise.get('html_tags', {}).get('examples', []))
    html_comment = (
        'Например, запись `<fone no>` похожа на тег, хотя по смыслу это подпись поля. '
        'Текущий шаблон удаляет её; это ограничение регулярного выражения.'
        if has_false_html else
        'При этом поиск HTML-тегов основан на регулярном выражении, поэтому отдельные '
        'похожие на теги текстовые записи могут определяться неточно.'
    )
    blocks.append("""## Что пришлось очищать

Я сначала посмотрел, какие элементы действительно встречаются в обучающей части.
Это важно для SMS: здесь есть номера телефонов, суммы, ссылки и разговорные сокращения.
Категории считались отдельно, поэтому одно сообщение может попасть сразу в несколько строк.

""" + '\n'.join(noise_lines) + f"""

Для адресов и других значимых элементов я использовал отдельные замены:
`[URL]`, `[EMAIL]`, `[PHONE]`, `[MONEY]`, `[NUM]`, `[USER]`,
`[EMOJI]` и `[EMOTICON]`. Они сохраняют информацию о типе фрагмента,
не заставляя модель запоминать конкретный номер или ссылку.
HTML-подобные конструкции удаляются. {html_comment}

После очистки каждое сообщение обрамляется маркерами `<s>` и `</s>`.
Эти маркеры нужны для обучения начала и окончания последовательности.
""")

    blocks.append(f"""## Стемминг и лемматизация

Я сравнил два варианта нормализации на одних и тех же токенах Train.
Стемминг выполнялся через Snowball, лемматизация — через WordNet
с предварительным определением части речи.

| Вариант | Уникальных слов | Изменение словаря |
|---|---:|---:|
| Исходные токены | {fmt_number(norms['raw_vocabulary'])} | — |
| После стемминга | {fmt_number(norms['stem_vocabulary'])} | −{fmt_number(norms['stem_reduction_pct'], 2)}% |
| После лемматизации | {fmt_number(norms['lemma_vocabulary'])} | −{fmt_number(norms['lemma_reduction_pct'], 2)}% |

Стемминг сократил словарь сильнее, чем лемматизация, но его результат
не всегда остаётся полноценным словом. В SMS к тому же много неформальных написаний,
которые словарный лемматизатор может не распознать. Для N-граммного генератора
я оставил очищенные, но **не стеммированные** слова, чтобы не терять грамматические формы.
""")

    typo_lines = ['| Первое слово | Частота | Второе слово | Частота | Расстояние | Предположение |',
                  '|---|---:|---|---:|---:|---|']
    for row in stats['typos']:
        typo_lines.append(
            f"| `{row['word_1']}` | {fmt_number(row['frequency_1'])} | `{row['word_2']}` "
            f"| {fmt_number(row['frequency_2'])} | {row['levenshtein']} | {row['category']} |"
        )
    blocks.append("""## Поиск похожих слов

Расстояние Левенштейна я реализовал самостоятельно методом динамического
программирования. Вместо всей таблицы храню две её строки, поэтому расход памяти —
`O(min(m, n))`, а время вычисления — `O(mn)`.

Сравнивать все слова попарно было бы долго. Для предварительного поиска я
использовал варианты написания с удалением одного-двух символов, а уже затем
перепроверял кандидатов собственным Левенштейном. Пары в таблице подбирались
с учётом разнообразия слов и типов различий.

""" + '\n'.join(typo_lines) + """

Здесь важно не путать похожее написание с настоящей ошибкой.
Например, слово с суффиксом `-s` может быть правильной грамматической формой,
а не опечаткой. Поэтому категории в последнем столбце — предположения,
а не результат проверки по словарю.
""")

    blocks.append(f"""## N-граммная модель

Основной запуск сделан с **N={model['n']}**: вероятность следующего токена
зависит от {model['n'] - 1} предыдущих. Словарь строится исключительно по Train.
Слова, встретившиеся реже **{model['rare_threshold_min_freq']} раз**, заменяются на `[UNK]`.
В результате словарь модели вместе с техническими токенами содержит
**{fmt_number(model['vocab_size_with_specials'])} элементов**.
Различных N-грамм порядка {model['n']} в обучении оказалось
**{fmt_number(model['ngrams_distinct'][str(model['n'])])}**.

Для триграммной модели в расчётах используется два начальных маркера `<s>`,
чтобы можно было предсказывать первое слово. Во внешнем тексте выводится один.
""" if model['n'] == 3 else f"""## N-граммная модель

В этом запуске используется биграммная модель (`N=2`): следующее слово
предсказывается по предыдущему. Словарь формируется только по Train,
минимальная частота — {model['rare_threshold_min_freq']}, размер словаря
с техническими токенами — {fmt_number(model['vocab_size_with_specials'])}.
Различных биграмм — {fmt_number(model['ngrams_distinct']['2'])}.
""")

    ppl_lines = ['| Метод | Perplexity | Нулевых вероятностей | Средний log-likelihood |',
                 '|---|---:|---:|---:|']
    labels = {'none': 'Без сглаживания', 'add_alpha': 'Add-α', 'jm': 'Jelinek–Mercer'}
    for method in ('none', 'add_alpha', 'jm'):
        result = perplexity[method]
        ppl = ('∞' if result['perplexity'] is None
               else fmt_number(result['perplexity'], 4))
        avg_ll = (fmt_number(result['mean_log_likelihood'], 4)
                  if result['mean_log_likelihood'] is not None else '—')
        ppl_lines.append(f"| {labels[method]} | {ppl} | "
                         f"{fmt_number(result['zero_probability_events'])} | {avg_ll} |")
    best = min(('add_alpha', 'jm'), key=lambda m: perplexity[m]['perplexity'])
    other = 'add_alpha' if best == 'jm' else 'jm'
    ratio = perplexity[other]['perplexity'] / perplexity[best]['perplexity']
    events = perplexity['none']['prediction_events']
    zeros = perplexity['none']['zero_probability_events']
    zero_share = 100 * zeros / max(1, events)
    unk_count = perplexity['jm']['test_unk_tokens']
    jm_weights = (f"λ₂={str(model['lambda2']).replace('.', ',')}"
                  if model['n'] == 2 else
                  f"λ₂={str(model['lambda2']).replace('.', ',')}, "
                  f"λ₃={str(model['lambda3']).replace('.', ',')}")
    blocks.append(fr"""## Сглаживание и оценка на Test

Для оценки я использовал логарифм правдоподобия. 
Вместо произведения маленьких вероятностей суммируются их логарифмы.
Это помогает избежать потери точности на длинной последовательности.
Число предсказываемых токенов Test, включая `</s>`, — **{fmt_number(events)}**.

""" + '\n'.join(ppl_lines) + f"""

Без сглаживания нулевая вероятность встретилась у **{fmt_number(zeros)} событий**
({fmt_number(zero_share, 2)}%). Поэтому полная перплексия равна бесконечности:
достаточно одной не встречавшейся на Train N-граммы.

Add-α (`α={str(model['alpha']).replace('.', ',')}`) добавляет небольшую вероятность
каждому слову словаря. Интерполяция Jelinek–Mercer
(`{jm_weights}`)
учитывает также более короткие контексты. В этом эксперименте лучше оказался
**{labels[best]}**: его перплексия ниже примерно в **{fmt_number(ratio, 2)} раза**.

В тестовых сообщениях **{fmt_number(unk_count)} токен** был заменён на `[UNK]`.
Это не устраняет проблему неизвестных N-грамм полностью: даже известные слова
могут встретиться в новой последовательности. Результат сравнения относится
к зафиксированным настройкам; параметры сглаживания отдельно не подбирались
по валидационной выборке.
""")

    generation_lines = []
    for i, sample in enumerate(generated, 1):
        generation_lines.append(
            f"**Сообщение {i}**\n\n> `{sample['text']}`\n\n"
            f"{generation_observation(sample)}"
        )
    blocks.append("""## Генерация сообщений

Я сгенерировал пять текстов на основе обученной модели с интерполяцией
Jelinek–Mercer. Генератор каждый раз начинает с `<s>` и продолжает выбор
следующего токена по условным вероятностям. Остановка происходит при `</s>`
или по ограничению длины.

Ниже — сами сообщения и первоначальные замечания о грамматике и смысле.
Это **качественный разбор**, а не автоматические экспертные баллы.

""" + '\n\n'.join(generation_lines) + """\n\nВ целом модель умеет воспроизводить короткие знакомые сочетания слов,
но плохо удерживает тему на протяжении целого сообщения. Наличие `</s>`
означает только завершение генерации, а не грамматическую правильность.
Особенно заметно это на длинных SMS. Для окончательной защиты полезно
самостоятельно перечитать каждый пример и при необходимости дополнить оценку.
""")

    duplicates = stats.get('clean_overlap')
    overlap_note = ''
    if duplicates is not None and duplicates['test_rows']:
        overlap_note = (f"\nПосле очистки обнаружилось {fmt_number(duplicates['unique_texts'])} "
                        f"одинаковых нормализованных строк между Train и Test; "
                        f"они затронули {fmt_number(duplicates['test_rows'])} сообщений Test. "
                        "Исходные точные дубликаты были удалены до разбиения, "
                        "но удаление пунктуации и приведение регистра могут сделать "
                        "разные сообщения одинаковыми. Такой эффект мог немного "
                        "упростить тест и требует внимания в следующих экспериментах.\n")
    blocks.append(f"""## Выводы

В ходе работы я рассмотрел особенности SMS как текстового корпуса, написал
очистку с отдельными правилами для типичных шумов, сравнил стемминг и
лемматизацию и реализовал собственный алгоритм Левенштейна.

Основной эксперимент показал, что для N-граммной модели сглаживание необходимо:
без него на Test встречается много сочетаний с нулевой вероятностью.
Из двух проверенных методов меньшую перплексию дал {labels[best]},
но сгенерированные тексты всё ещё часто теряют грамматику и смысл.
Для такой модели это ожидаемо: она учитывает короткую историю, а не всю мысль.
{overlap_note}
При дальнейшем развитии работы стоит подобрать параметры на отдельной
валидационной части, аккуратнее обработать HTML-подобные записи и сравнить
качество генерации при других размерах N. Эти дополнительные эксперименты
в результаты текущего запуска не включены.

Числа и тексты в отчёте получены из этого запуска. Подробные данные лежат в
`metrics.json`, `train_noise.json`, `normalization.json`, `levenshtein_top10.json`.
Разбиение сохранено в `split_ids.json`, очищенные сообщения — в CSV,
а графики — в PNG. При повторном запуске отчёт создаётся заново из новых значений.
""")

    (out / 'REPORT.md').write_text('\n\n'.join(block.strip() for block in blocks).strip() + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description='ЛР №1: обработка SMS и N-граммная модель')
    parser.add_argument('--dataset', default='uci', help='uci или путь к CSV/SMSSpamCollection')
    parser.add_argument('--text-column', default='text')
    parser.add_argument('--label-column', default='label')
    parser.add_argument('--out', default='outputs/sms_spam')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n', type=int, choices=(2, 3), default=3)
    parser.add_argument('--min-freq', type=int, default=2)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--max-generate', type=int, default=30)
    parser.add_argument('--typo-candidates', type=int, default=3000)
    args = parser.parse_args()

    if args.min_freq < 1:
        parser.error('--min-freq должен быть >= 1')

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset, args.text_column, args.label_column)
    removed = dataset.attrs['removed_exact_duplicates']
    train, test = train_test_split(
        dataset,
        train_size=0.8,
        test_size=0.2,
        stratify=dataset['label'],
        random_state=args.seed,
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    print(f'[DATA] Всего={len(dataset)} Train={len(train)} Test={len(test)}; '
          f'удалено дубликатов={removed}')

    dump_json(out / 'split_ids.json', {
        'seed': args.seed,
        'train_ids': train['document_id'].tolist(),
        'test_ids': test['document_id'].tolist(),
        'train_label_counts': train['label'].value_counts().to_dict(),
        'test_label_counts': test['label'].value_counts().to_dict(),
    })

    eda, noise = raw_train_eda(train, out)
    train_tokens = [with_markers(clean_tokens(text)) for text in train['text']]
    test_tokens = [with_markers(clean_tokens(text)) for text in test['text']]

    train_clean_set = {' '.join(tokens) for tokens in train_tokens}
    matches = [
        ' '.join(tokens)
        for tokens in test_tokens
        if ' '.join(tokens) in train_clean_set
    ]
    clean_overlap = {'unique_texts': len(set(matches)), 'test_rows': len(matches)}

    for data, sequences, filename in (
        (train, train_tokens, 'train_clean.csv'),
        (test, test_tokens, 'test_clean.csv'),
    ):
        table = data.copy()
        table['clean_text'] = [' '.join(tokens) for tokens in sequences]
        table.to_csv(out / filename, index=False, encoding='utf-8-sig')
    print('[PREPROCESS] Очищенные Train/Test сохранены')

    normalization = normalize_comparison(train_tokens, out)
    print(f"[NORMALIZATION] vocabulary: original={normalization['raw_vocabulary']}, "
          f"stem={normalization['stem_vocabulary']}, lemma={normalization['lemma_vocabulary']}")

    typos = typo_candidates(train_tokens, out, args.typo_candidates)
    print(f'[LEVENSHTEIN] найдено {len(typos)} кандидатов для таблицы')

    language_model = NGramLM(n=args.n, min_freq=args.min_freq, alpha=args.alpha)
    language_model.fit(train_tokens)

    methods = ('none', 'add_alpha', 'jm')
    evaluations = {
        method: language_model.perplexity(test_tokens, method)
        for method in methods
    }
    for method, metrics in evaluations.items():
        print(f"[PPL] {method:10s} PPL={metrics['perplexity_display']:>12s}, "
              f"zero={metrics['zero_probability_events']}")

    random_generator = random.Random(args.seed)
    generated = [
        language_model.generate(random_generator, args.max_generate, method='jm')
        for _ in range(5)
    ]
    for i, sample in enumerate(generated, 1):
        print(f"[GENERATE {i}] {sample['text']}")

    review_rows = [
        {
            'sample_id': i,
            'generated_text': sample['text'],
            'ended_with_eos': sample['terminated_by_eos'],
        }
        for i, sample in enumerate(generated, 1)
    ]
    pd.DataFrame(review_rows).to_csv(
        out / 'generated_review_template.csv', index=False, encoding='utf-8-sig'
    )

    stats = {
        'dataset': dataset.attrs['source_path'],
        'total_documents': len(dataset),
        'removed_duplicates': removed,
        'train_documents': len(train),
        'test_documents': len(test),
        'seed': args.seed,
        'train_eda': eda,
        'noise': noise,
        'normalization': normalization,
        'typos': typos,
        'model': language_model.stats(),
        'perplexity': evaluations,
        'generated': generated,
        'clean_overlap': clean_overlap,
        'parameters': vars(args),
    }
    dump_json(out / 'metrics.json', stats)
    dump_json(out / 'vocabulary.json', {
        'tokens': sorted(language_model.vocab),
        'size': len(language_model.vocab),
    })
    markdown_report(stats, out)
    print(f'[DONE] Артефакты и отчёт: {out}')


if __name__ == '__main__':
    main()
