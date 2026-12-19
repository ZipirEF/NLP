from collections import Counter
from functools import lru_cache

from pymorphy3 import MorphAnalyzer


EN_FORMS = {"he": ("Masc", "Sing"), "she": ("Fem", "Sing"),
            "they": ("", "Plur"), "it": ("Neut", "Sing")}
RU_FORMS = {"он": ("Masc", "Sing"), "она": ("Fem", "Sing"),
            "они": ("", "Plur"), "это": ("Neut", "Sing")}
EN_GENDER = {
    **dict.fromkeys(("father", "dad", "husband", "son", "brother", "man", "boy",
                     "boyfriend", "uncle", "grandfather", "gentleman"), "Masc"),
    **dict.fromkeys(("mother", "mum", "mom", "wife", "daughter", "sister", "woman",
                     "girl", "girlfriend", "aunt", "grandmother", "lady"), "Fem"),
}
EN_PERSON = {"friend", "doctor", "teacher", "dentist", "parent", "person",
             "colleague", "kid", "boss", "manager", "child", "student", "baby"}
CASES = {"Nom": "nomn", "Gen": "gent", "Dat": "datv",
         "Acc": "accs", "Ins": "ablt", "Loc": "loct"}
NOMINALS = {"NOUN", "PROPN"}
TIME_NOUNS = {"год", "век", "время", "день", "месяц", "неделя", "г."}
EN_ENTITY_PENALTY = {"ORG", "GPE", "LOC", "FAC", "DATE", "TIME", "MONEY",
                     "CARDINAL", "QUANTITY", "WORK_OF_ART"}
SUBJECT_DEPS = {"nsubj", "nsubjpass"}
WINDOW = 2


def feature(token, name):
    return next(iter(token.morph.get(name)), "")


def ancestors(token):
    return {item.i: depth for depth, item in enumerate((token, *token.ancestors))}


def dependency_distance(pronoun, candidate, sentence_gap):
    first = ancestors(pronoun)
    second = ancestors(candidate)
    if sentence_gap:
        return max(first.values()) + max(second.values()) + 3 * sentence_gap
    return min(first[i] + second[i] for i in first.keys() & second.keys())


def noun_candidate(token):
    return token.pos_ in NOMINALS and token.dep_ not in {
        "compound", "flat", "flat:name", "fixed", "appos:trans"
    }


def usable_pronoun(token, lang):
    if token.pos_ not in {"PRON", "DET"} or token.dep_ in {"det", "poss"}:
        return False
    if token.dep_.split(":")[0] == "expl":
        return False
    if lang == "ru":
        return token.lower_ != "это" or token.dep_.split(":")[0] in {
            "nsubj", "obj", "iobj", "obl", "ROOT"
        }
    if token.lower_ == "it" and token.dep_.split(":")[0] in SUBJECT_DEPS:
        predicate = token.head
        if predicate.lemma_ in {"rain", "snow", "drizzle", "hail", "seem", "appear"}:
            return False
        if any(child.dep_ == "csubj" for child in predicate.children):
            return False
        if predicate.lemma_ == "be" and any(
            child.ent_type_ in {"DATE", "TIME"}
            or (child.dep_ == "acomp" and child.lemma_ in {"true", "possible", "likely"})
            for child in predicate.children
        ):
            return False
    return True


def candidate_score(pronoun, candidate, lang, sentence_gap, gender, number):
    noun_number = feature(candidate, "Number")
    if noun_number and number and noun_number != number:
        return None
    noun_gender = feature(candidate, "Gender")
    is_person = False
    if lang == "en":
        noun_gender = EN_GENDER.get(candidate.lemma_.lower(), noun_gender)
        is_person = (bool(noun_gender) or candidate.ent_type_ == "PERSON"
                     or candidate.lemma_.lower() in EN_PERSON)
    if gender and noun_gender and noun_gender != gender:
        return None

    distance = dependency_distance(pronoun, candidate, sentence_gap)
    score = distance + min((pronoun.i - candidate.i) / 8, 2)
    role = candidate.head.dep_ if candidate.dep_ == "appos" else candidate.dep_
    if role.startswith("nsubj"):
        score -= 1.5
    temporal = candidate.ent_type_ in {"DATE", "TIME"} or (
        lang == "ru" and candidate.lemma_.lower() in TIME_NOUNS
    )
    if temporal:
        score += 3
    if gender and noun_gender == gender:
        score -= 1
    if not noun_number:
        score += 0.5
    if lang == "en" and gender in {"Masc", "Fem"} and not is_person:
        score += 2.5
        if candidate.ent_type_ in EN_ENTITY_PENALTY:
            score += 1
    if lang == "en" and gender == "Neut" and is_person:
        score += 3
    return score, distance, -candidate.i


@lru_cache(maxsize=1)
def russian_morphology():
    return MorphAnalyzer()


def replacement_text(pronoun, candidate, lang):
    if lang == "ru":
        number = {"Sing": "sing", "Plur": "plur"}.get(feature(candidate, "Number"))
        pronoun_case = feature(pronoun, "Case") or (
            "Acc" if pronoun.dep_ == "obj" else "Nom"
        )
        if pronoun_case == feature(candidate, "Case"):
            word = candidate.text if candidate.pos_ == "PROPN" else candidate.lower_
        else:
            target = {CASES.get(pronoun_case), number} - {None}
            parses = russian_morphology().parse(candidate.text)
            matching = [item for item in parses
                        if item.normal_form == candidate.lemma_.lower()]
            noun = next((item for item in matching or parses
                         if item.tag.POS == "NOUN"), None)
            inflected = noun.inflect(target) if target and noun else None
            if inflected is None:
                return ""
            word = inflected.word
            if candidate.pos_ == "PROPN" and candidate.text[0].isupper():
                word = word[0].upper() + word[1:]
    else:
        word = candidate.text if candidate.pos_ == "PROPN" else candidate.lower_
        if candidate.pos_ == "NOUN":
            determiner = next((child for child in candidate.children
                               if child.dep_ in {"det", "poss"}), None)
            if determiner is not None:
                prefix = {"a": "the", "an": "the"}.get(determiner.lower_, determiner.lower_)
                word = f"{prefix} {word}"
            elif feature(candidate, "Number") == "Sing":
                word = f"the {word}"
    if pronoun.i == pronoun.sent.start:
        word = word[0].upper() + word[1:]
    return word


def resolve_anaphora(doc, lang):
    forms = EN_FORMS if lang == "en" else RU_FORMS
    sentences = list(doc.sents)
    sentences_by_token = {token.i: i for i, sent in enumerate(sentences) for token in sent}
    nouns = [token for token in doc if noun_candidate(token)]
    edits = {}
    rows = []
    occurrences = Counter()
    for pronoun in doc:
        if pronoun.lower_ not in forms:
            continue
        occurrences[pronoun.lower_] += 1
        expected_gender, expected_number = forms[pronoun.lower_]
        number = feature(pronoun, "Number") or expected_number
        gender = (feature(pronoun, "Gender") or expected_gender) if number != "Plur" else ""
        sent_no = sentences_by_token[pronoun.i]
        candidates = [
            noun for noun in nouns
            if noun.i < pronoun.i and sent_no - sentences_by_token[noun.i] <= WINDOW
        ]
        baseline = candidates[-1] if candidates else None
        best, distance, replacement = None, "", ""
        status = "нет согласуемого кандидата"
        if usable_pronoun(pronoun, lang):
            ranked = []
            for noun in candidates:
                gap = sent_no - sentences_by_token[noun.i]
                score = candidate_score(pronoun, noun, lang, gap, gender, number)
                if score is not None:
                    ranked.append((score, noun))
            for score, noun in sorted(ranked):
                replacement = replacement_text(pronoun, noun, lang)
                if replacement:
                    best, distance = noun, score[1]
                    edits[pronoun.idx] = (len(pronoun), replacement)
                    status = "заменено"
                    break
            if ranked and best is None:
                status = "не удалось образовать словоформу"
        else:
            status = "нереферентное употребление или другая часть речи"

        rows.append({
            "form": pronoun.lower_, "occurrence": occurrences[pronoun.lower_],
            "pronoun": pronoun.text, "offset": pronoun.idx, "pos": pronoun.pos_,
            "dependency": pronoun.dep_, "gender": gender, "number": number,
            "antecedent": best.text if best is not None else "",
            "antecedent_offset": best.idx if best is not None else "",
            "baseline": baseline.text if baseline is not None else "",
            "baseline_offset": baseline.idx if baseline is not None else "",
            "distance": distance, "replacement": replacement, "status": status,
            "context": doc[sentences[max(0, sent_no - WINDOW)].start:pronoun.sent.end].text,
            "original": pronoun.sent.text, "changed": pronoun.sent.text,
        })

    changed_sentences = {}
    for sent in sentences:
        changed = sent.text
        for token in reversed(sent):
            if token.idx in edits:
                length, word = edits[token.idx]
                offset = token.idx - sent.start_char
                changed = changed[:offset] + word + changed[offset + length:]
        changed_sentences[sent.start] = changed
    starts = {token.idx: sent.start for sent in sentences for token in sent}
    for row in rows:
        row["changed"] = changed_sentences[starts[row["offset"]]]
    return rows

