import csv
import json
import random
import re
import zlib
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import torch
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from transformers import BertForSequenceClassification, BertTokenizerFast


BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
OUT = BASE / 'outputs'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
MODEL = 'google/bert_uncased_L-2_H-128_A-2'
REVISION = '30b0a37ccaaa32f332884b96992754e246e48c5f'
PATTERN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def tokenize(text):
    return PATTERN.findall(text.casefold().replace('’', "'"))


def load_data():
    path = DATA / 'SMSSpamCollection'
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        url = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
        with urlopen(url, timeout=60) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                path.write_bytes(archive.read(path.name))
    unique = {}
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        label, text = line.split('\t', 1)
        key = tuple(tokenize(text))
        if label not in ('ham', 'spam') or not text.strip():
            raise ValueError(number)
        if key in unique and unique[key][1] != label:
            raise ValueError(number)
        unique.setdefault(key, (number, label, text))
    ids, labels, texts = zip(*unique.values())
    y = np.array(labels) == 'spam'
    train, test = train_test_split(np.arange(len(y)), test_size=.2,
                                   stratify=y, random_state=SEED)
    train, val = train_test_split(train, test_size=.15, stratify=y[train],
                                  random_state=SEED)
    return np.array(ids), np.array(texts), y.astype(np.int64), (train, val, test)


def plot_words(wv):
    words = ['prize', 'love', 'call', 'home', 'free']
    neighbors = {w: wv.most_similar(w, topn=5) for w in words}
    selected = list(dict.fromkeys(words + [v for group in neighbors.values()
                                           for v, score in group] + wv.index_to_key[:110]))
    vectors = normalize(wv[selected])
    clusters = KMeans(5, n_init=20, random_state=SEED).fit_predict(vectors)
    points = TSNE(random_state=SEED, perplexity=15, init='pca').fit_transform(vectors)
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.scatter(*points.T, c=clusters, cmap='tab10', s=32)
    for word, point in zip(selected, points):
        ax.annotate(word, point, xytext=(3, 3), textcoords='offset points',
                    weight='bold' if word in words else 'normal')
    ax.set(title=f'Word2Vec • {len(selected)} слов, цвет обозначает кластер KMeans',
           xlabel='t-SNE 1', ylabel='t-SNE 2')
    fig.savefig(OUT / 'words.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    return neighbors, [[w for w, label in zip(selected, clusters) if label == i]
                       for i in range(5)]


class BiGRU(nn.Module):
    def __init__(self, weights, static):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(weights.clone(), freeze=static, padding_idx=0)
        self.gru = nn.GRU(weights.size(1), 48, batch_first=True, bidirectional=True)
        self.head = nn.Linear(96, 2)
        if not static:
            nn.init.normal_(self.embedding.weight, std=.1)
            with torch.no_grad():
                self.embedding.weight[0].zero_()

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths, batch_first=True,
                                      enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(torch.cat(list(hidden), dim=1))


def run_epoch(model, features, labels, indices, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    losses, predictions = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(indices), 64):
            batch = indices[start:start + 64]
            if isinstance(model, BiGRU):
                rows = [features[i] for i in batch]
                lengths = torch.tensor([len(row) for row in rows])
                logits = model(pad_sequence(rows, batch_first=True).to(DEVICE), lengths)
            else:
                logits = model(**{k: v[batch] for k, v in features.items()}).logits
            target = labels[batch]
            loss = loss_fn(logits, target)
            losses.append(loss.detach())
            predictions.append(logits.detach().argmax(1))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
    return torch.cat(losses).mean().item(), torch.cat(predictions).cpu().numpy()


def fit_network(model, features, y, split, rate):
    train, val, test = split
    model.to(DEVICE)
    labels = torch.tensor(y, device=DEVICE)
    weights = len(train) / (2 * np.bincount(y[train]))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=DEVICE,
                                                      dtype=torch.float), reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    rng = np.random.default_rng(SEED)
    history = []
    best = -1
    for epoch in range(1, 21):
        run_epoch(model, features, labels, rng.permutation(train), loss_fn, optimizer)
        row = {'epoch': epoch}
        for name, indices in [('train', train), ('val', val)]:
            loss, pred = run_epoch(model, features, labels, indices, loss_fn)
            row[name + '_loss'] = loss
            row[name + '_f1'] = float(f1_score(y[indices], pred, average='macro'))
        history.append(row)
        print(epoch, round(row['val_f1'], 4), flush=True)
        if row['val_f1'] > best:
            best = row['val_f1']
            best_epoch = epoch
            state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= 3:
            break
    model.load_state_dict(state)
    return history, best_epoch


import matplotlib.pyplot as plt


def plot_history(models, output):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained')
    for column, name in enumerate(('Static', 'Dynamic', 'BERT')):
        row = models[name]
        epochs = [entry['epoch'] for entry in row['history']]
        axes[0, column].set_title(name)
        for ax, metric, label in zip(axes[:, column], ('loss', 'f1'), ('Loss', 'Macro F1')):
            for part in ('train', 'val'):
                values = [entry[part + '_' + metric] for entry in row['history']]
                ax.plot(epochs, values, 'o-', label=part)
            ax.axvline(row['best_epoch'], ls=':', color='gray', label='Выбор')
            ax.set(xlabel='Эпоха', ylabel=label, xticks=epochs)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.savefig(output / 'history.png', dpi=160)
    plt.close(fig)

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    OUT.mkdir(exist_ok=True)
    ids, texts, y, split = load_data()
    train, val, test = split
    results = {'device': torch.cuda.get_device_name() if DEVICE.type == 'cuda' else 'CPU',
               'split': {}, 'models': {}}
    for name, part in zip(('train', 'val', 'test'), split):
        results['split'][name] = {'ids': ids[part].tolist(), 'spam': int(y[part].sum())}
    predictions = {'id': ids[test], 'spam': y[test]}

    def record(name, pred, seconds, history=None, best_epoch=None):
        p, r, f, _ = precision_recall_fscore_support(y[test], pred, average='macro',
                                                    zero_division=0)
        row = dict(precision=float(p), recall=float(r), f1=float(f), seconds=seconds,
                   matrix=confusion_matrix(y[test], pred).tolist())
        if history:
            row.update(history=history, best_epoch=best_epoch)
        results['models'][name] = row
        predictions[name] = pred
        print(name, f, seconds, flush=True)

    start = perf_counter()
    tfidf = TfidfVectorizer(analyzer=tokenize)
    sparse = tfidf.fit_transform(texts[train])
    vector_time = perf_counter() - start
    for name, clf in [('MultinomialNB', MultinomialNB()),
                      ('LinearSVC', LinearSVC(class_weight='balanced', random_state=SEED))]:
        start = perf_counter()
        weights = compute_sample_weight('balanced', y[train]) if name == 'MultinomialNB' else None
        clf.fit(sparse, y[train], sample_weight=weights)
        elapsed = perf_counter() - start
        record(name, clf.predict(tfidf.transform(texts[test])), vector_time + elapsed)

    tokens = list(map(tokenize, texts))
    start = perf_counter()
    wv = Word2Vec([tokens[i] for i in train], vector_size=64, window=4, min_count=1,
                  sg=1, epochs=30, seed=SEED, workers=1, hashfxn=stable_hash).wv
    word_time = perf_counter() - start
    results['word_seconds'] = word_time
    results['neighbors'], results['clusters'] = plot_words(wv)
    start = perf_counter()
    sequences = [torch.tensor([wv.key_to_index[w] + 1 for w in row if w in wv] or [0])
                 for row in tokens]
    matrix = torch.from_numpy(np.vstack((np.zeros((1, 64), dtype='f'), wv.vectors)))
    sequence_time = perf_counter() - start
    dense = np.stack([matrix[row].mean(0).numpy() for row in sequences])
    lr = LogisticRegression(class_weight='balanced', max_iter=1000).fit(dense[train], y[train])
    elapsed = perf_counter() - start
    record('LogReg', lr.predict(dense[test]), word_time + elapsed)

    for name in ('Static', 'Dynamic', 'BERT'):
        torch.manual_seed(SEED)
        print(name, flush=True)
        if name == 'BERT':
            source = DATA if (DATA / 'model.safetensors').exists() else MODEL
            tokenizer = BertTokenizerFast.from_pretrained(source, revision=REVISION)
            model = BertForSequenceClassification.from_pretrained(source, revision=REVISION)
            start = perf_counter()
            features = tokenizer(texts.tolist(), padding='max_length', truncation=True,
                                 max_length=96, return_tensors='pt').to(DEVICE)
            rate = 5e-5
        else:
            start = perf_counter()
            features = sequences
            model = BiGRU(matrix, name == 'Static')
            rate = .003
        history, epoch = fit_network(model, features, y, split, rate)
        elapsed = perf_counter() - start
        _, pred = run_epoch(model, features, torch.tensor(y, device=DEVICE), test,
                            nn.CrossEntropyLoss(reduction='none'))
        record(name, pred, elapsed + (sequence_time if name != 'BERT' else 0)
               + (word_time if name == 'Static' else 0), history, epoch)

    (OUT / 'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    with (OUT / 'predictions.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(predictions)
        writer.writerows(zip(*predictions.values()))
    plot_history(results['models'], OUT)


def stable_hash(word):
    return zlib.crc32(word.encode())


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
