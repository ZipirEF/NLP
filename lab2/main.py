import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import spacy

from anaphora import resolve_anaphora
from report import draw_dependencies, draw_pos, generate_report


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SMS_ARCHIVE = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
CLASSES = ("ham", "spam")
SUBJECT_DEPS = {"nsubj", "nsubjpass", "nsubj:pass"}
SUBJECT_POS = {"NOUN", "PROPN", "PRON"}
TOKEN_FIELDS = ("sms_line", "class", "sentence", "token_index", "offset", "token",
                "lemma", "upos", "tag", "morph", "dependency", "head_index",
                "counted_for_pos")
COREF_FIELDS = ("source_id", "language", "class", "form", "occurrence", "pronoun",
                "offset", "pos", "dependency", "gender", "number", "antecedent",
                "antecedent_offset", "baseline", "baseline_offset", "distance",
                "replacement", "status", "context", "original", "changed")


@dataclass(frozen=True)
class Message:
    line: int
    label: str
    text: str


def load_sms(path, download):
    if not path.is_file() and download:
        with urlopen(SMS_ARCHIVE, timeout=45) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                content = archive.read("SMSSpamCollection")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    content = path.read_bytes()
    messages = {}
    labels = {}
    raw_count = 0
    for line_number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        label, separator, text = line.partition("\t")
        label = label.strip()
        if not separator or label not in CLASSES or not text.strip():
            raise ValueError(f"Некорректная запись SMS в строке {line_number}")
        raw_count += 1
        if text in labels:
            if labels[text] != label:
                raise ValueError(f"Повтор SMS с разными метками в строке {line_number}")
            continue
        labels[text] = label
        messages[line_number] = Message(line_number, label, text)
    if set(labels.values()) != set(CLASSES):
        raise ValueError("Корпус должен содержать сообщения обоих классов")
    return messages, raw_count, sha256(content).hexdigest()


def lexical_tokens(sentence):
    return [token for token in sentence if not token.is_space and not token.is_punct]


def verbal_subjects(predicate):
    head = predicate
    while True:
        subjects = [child for child in head.children if child.dep_ in SUBJECT_DEPS]
        if subjects or head.dep_ != "conj" or head.head.pos_ not in {"VERB", "AUX"}:
            return [subject for subject in subjects if subject.pos_ in SUBJECT_POS]
        head = head.head


def extract_pairs(sentence):
    for predicate in sentence:
        if predicate.pos_ not in {"VERB", "AUX"} or predicate.dep_ in {
            "aux", "auxpass", "aux:pass", "cop"
        }:
            continue
        negated = any(child.dep_ == "neg" or child.lower_ in {"not", "n't", "never"}
                      for child in predicate.children)
        for subject in verbal_subjects(predicate):
            words = (subject.lemma_.lower(), predicate.lemma_.lower())
            if all(words):
                yield words, negated


def select_sentences(candidates):
    result = []
    seen_texts = set()
    for label in CLASSES:
        ranked = sorted(candidates[label], key=lambda item: (
            abs(item["length"] - 11), item["digest"], item["sms_line"], item["sentence"]
        ))
        distinct = set()
        for item in ranked:
            normalized = " ".join(item["text"].casefold().split())
            if item["sms_line"] in distinct or normalized in seen_texts:
                continue
            distinct.add(item["sms_line"])
            seen_texts.add(normalized)
            result.append({**item, "id": len(result) + 1})
            if len(distinct) == 5:
                break
        if len(distinct) != 5:
            raise ValueError(f"Недостаточно предложений длиной 8–15 для класса {label}")
    return result


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def reference_offset(text, word, occurrence=1):
    matches = list(re.finditer(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.I))
    if not 1 <= occurrence <= len(matches):
        raise ValueError(f"Не найдено вхождение №{occurrence} слова {word!r}")
    return matches[occurrence - 1].start()


def review_pos(documents, items):
    rows = []
    for item in items:
        doc = documents.get(item["sms_line"])
        if doc is None:
            continue
        offset = reference_offset(doc.text, item["word"], item.get("occurrence", 1))
        tokens = [token for token in doc if token.idx == offset
                  and token.lower_ == item["word"].lower()]
        if len(tokens) != 1:
            continue
        token = tokens[0]
        if token.pos_ != item["expected"]:
            rows.append({**item, "word": token.text, "actual": token.pos_,
                         "context": token.sent.text})
    return rows


def reference_audit(entries, documents, predictions, language):
    rows = []
    for item in entries:
        source = str(item["sms_line"]) if language == "en" else item["sent_id"]
        if source not in documents:
            continue
        doc = documents[source]
        row = predictions[(source, item["form"], item.get("occurrence", 1))]
        gold = item["gold"]
        expected = reference_offset(doc.text, gold, item.get("gold_occurrence", 1)) if gold else ""
        rows.append({**row, "gold": gold or "", "gold_offset": expected,
                     "correct": row["antecedent_offset"] == expected,
                     "baseline_correct": row["baseline_offset"] == expected,
                     "interpretation": item["interpretation"]})
    return rows


def summarize_references(rows):
    return {
        "occurrences": len(rows),
        "nominal_gold": sum(bool(row["gold"]) for row in rows),
        "replaced": sum(bool(row["replacement"]) for row in rows),
        "correct": sum(row["correct"] for row in rows),
        "baseline_correct": sum(row["baseline_correct"] for row in rows),
    }


def distribute_pos(pos_counts):
    merged = pos_counts["ham"] + pos_counts["spam"]
    totals = {label: pos_counts[label].total() for label in CLASSES}
    if min(totals.values()) == 0:
        raise ValueError("В одном из классов отсутствуют токены для подсчёта POS")
    rows = []
    for tag in sorted(merged, key=lambda item: (-merged[item], item)):
        row = {"upos": tag, "count": merged[tag],
               "percent": merged[tag] * 100 / merged.total()}
        for label in CLASSES:
            row[f"{label}_count"] = pos_counts[label][tag]
            row[f"{label}_percent"] = pos_counts[label][tag] * 100 / totals[label]
        row["delta_spam_ham_pp"] = row["spam_percent"] - row["ham_percent"]
        rows.append(row)
    return rows


def rank_pairs(pair_counts, negated_counts):
    all_pairs = pair_counts["ham"] + pair_counts["spam"]
    keys = sorted(all_pairs, key=lambda pair: (-all_pairs[pair], pair))[:20]
    return [{"rank": rank, "subject": key[0], "action": key[1], "count": all_pairs[key],
             "ham": pair_counts["ham"][key], "spam": pair_counts["spam"][key],
             "negated": negated_counts[key]}
            for rank, key in enumerate(keys, 1)]


def analyze_sms(messages, nlp, output, audit):
    pos_counts = {label: Counter() for label in CLASSES}
    pair_counts = {label: Counter() for label in CLASSES}
    tree_samples = {label: [] for label in CLASSES}
    negated_counts = Counter()
    sentence_counts = Counter()
    reviewed_lines = {item["sms_line"] for name in ("pos", "anaphora_en", "patterns")
                      for item in audit[name]}
    reviewed_docs = {}
    coref = []
    with (output / "tokens.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(TOKEN_FIELDS)
        for doc, message in nlp.pipe(
            ((message.text, message) for message in messages.values()),
            as_tuples=True, batch_size=64,
        ):
            label = message.label
            if message.line in reviewed_lines:
                reviewed_docs[message.line] = doc
            for number, sentence in enumerate(doc.sents, 1):
                sentence_counts[label] += 1
                lexical = lexical_tokens(sentence)
                counted = {token.i for token in lexical}
                writer.writerows((message.line, label, number, token.i, token.idx,
                                  token.text, token.lemma_, token.pos_, token.tag_,
                                  str(token.morph), token.dep_, token.head.i, token.i in counted)
                                 for token in sentence)
                pos_counts[label].update(token.pos_ for token in lexical)
                for pair, negated in extract_pairs(sentence):
                    pair_counts[label][pair] += 1
                    if negated:
                        negated_counts[pair] += 1
                text = sentence.text.rstrip()
                if (8 <= len(lexical) <= 15 and len(text) <= 120
                        and text.endswith((".", "?", "!"))
                        and not any(t.like_url or t.like_email or len(t) > 25 for t in sentence)):
                    tree_samples[label].append({
                        "sms_line": message.line, "class": label, "sentence": number,
                        "length": len(lexical), "span": sentence, "text": text,
                        "digest": sha256(text.encode()).hexdigest(),
                    })
            coref.extend({"source_id": str(message.line), "language": "en",
                          "class": label, **row} for row in resolve_anaphora(doc, "en"))
    return (pos_counts, pair_counts, negated_counts, sentence_counts,
            select_sentences(tree_samples), coref, reviewed_docs)


def pattern_review(items, docs):
    reviews = []
    for item in items:
        doc = docs.get(item["sms_line"])
        if doc is None:
            continue
        pair = tuple(item["pair"])
        matches = [sent for sent in doc.sents
                   if any(words == pair for words, _ in extract_pairs(sent))]
        if matches:
            reviews.append({**item, "sentence": matches[0].text})
    return reviews


def main():
    parser = argparse.ArgumentParser(description="Морфология и синтаксис SMS")
    parser.add_argument("--dataset", type=Path, default=None, help="Исходный TSV UCI")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    dataset = args.dataset or DATA / "SMSSpamCollection"
    messages, raw_count, dataset_hash = load_sms(dataset, args.dataset is None)
    args.output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf-8"))
    local_reference = audit["sms_sha256"] == dataset_hash
    if not local_reference:
        audit.update(pos=[], anaphora_en=[], patterns=[])

    nlp_en = spacy.load("en_core_web_sm")
    nlp_ru = spacy.load("ru_core_news_sm")
    (pos_counts, pair_counts, negated_counts, sentence_counts,
     selected, coref, en_docs) = analyze_sms(messages, nlp_en, args.output, audit)

    ru_docs = {
        source["id"]: doc for doc, source in nlp_ru.pipe(
            ((item["text"], item) for item in audit["russian_texts"]), as_tuples=True
        )
    }
    for source, doc in ru_docs.items():
        coref.extend({"source_id": source, "language": "ru",
                      "class": "", **row} for row in resolve_anaphora(doc, "ru"))

    predictions = {(row["source_id"], row["form"], row["occurrence"]): row for row in coref}
    en_audit = reference_audit(audit["anaphora_en"],
                               {str(k): v for k, v in en_docs.items()}, predictions, "en")
    ru_audit = reference_audit(audit["anaphora_ru"], ru_docs, predictions, "ru")
    pos_audit = review_pos(en_docs, audit["pos"])
    pattern_audit = pattern_review(audit["patterns"], en_docs)

    pos = distribute_pos(pos_counts)
    pairs = rank_pairs(pair_counts, negated_counts)
    tree_dir = args.output / "dependencies"
    tree_dir.mkdir(exist_ok=True)
    for item in selected:
        draw_dependencies(item, tree_dir / f'{item["id"]:02}.png')
    draw_pos(pos, args.output)
    write_csv(args.output / "pos_distribution.csv", list(pos[0]), pos)
    write_csv(args.output / "subject_action_top20.csv",
              ("rank", "subject", "action", "count", "ham", "spam", "negated"), pairs)
    write_csv(args.output / "anaphora.csv", COREF_FIELDS, coref)
    write_csv(args.output / "anaphora_audit.csv",
              (*COREF_FIELDS, "gold", "gold_offset", "correct", "baseline_correct",
               "interpretation"), en_audit + ru_audit)

    metrics = {
        "source_sha256": dataset_hash, "raw_documents": raw_count,
        "documents": dict(Counter(message.label for message in messages.values())),
        "removed_exact_duplicates": raw_count - len(messages),
        "spacy": spacy.__version__,
        "models": {nlp.lang: f'{nlp.meta["name"]} {nlp.meta["version"]}'
                   for nlp in (nlp_en, nlp_ru)},
        "sentences": dict(sentence_counts),
        "pos_tokens": {label: pos_counts[label].total() for label in CLASSES},
        "pair_occurrences": {label: pair_counts[label].total() for label in CLASSES},
        "distinct_pairs": len(pair_counts["ham"] + pair_counts["spam"]),
        "reviewed_pos_errors": len(pos_audit),
        "dependencies": [{key: item[key] for key in
                          ("id", "sms_line", "class", "sentence", "length", "text")}
                         for item in selected],
        "coreference": {
            lang: {"found": sum(row["language"] == lang for row in coref),
                   "replaced": sum(row["language"] == lang and bool(row["replacement"])
                                   for row in coref),
                   "audit": summarize_references(rows)}
            for lang, rows in (("en", en_audit), ("ru", ru_audit))
        },
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    control_text = "На столе лежало письмо. Это было адресовано директору."
    demonstrative_control = resolve_anaphora(nlp_ru(control_text), "ru")[0]
    generate_report(args.output, metrics, pos, pos_audit, pairs, pattern_audit,
                    en_audit + ru_audit, demonstrative_control)
    print(f"SMS: {len(messages)}. Токенов для POS: {sum(metrics['pos_tokens'].values())}. "
          f"Деревьев: {len(selected)}. Различных пар: {metrics['distinct_pairs']}.")


if __name__ == "__main__":
    main()

