from collections import Counter

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as PlotPath


INK = "#16223b"
TEAL = "#087e88"
GOLD = "#b76626"


def fmt(value, decimals=0, signed=False):
    sign = "+" if signed else ""
    return f"{value:{sign},.{decimals}f}".replace(",", "\u00a0").replace(".", ",")


def md(value):
    return str(value).replace("|", r"\|").replace("\r", "").replace("\n", " ")


def draw_pos(distribution, output):
    rows = distribution[:12][::-1]
    tags = [row["upos"] for row in rows]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(8, 5.2), layout="constrained")
    bars = ax.barh(tags, [row["count"] for row in rows], color=TEAL)
    ax.bar_label(bars, labels=[fmt(row["count"]) for row in rows], padding=4)
    ax.margins(x=0.17)
    ax.set(title="Части речи во всём корпусе SMS", xlabel="Количество токенов", ylabel="UPOS")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.24)
    ax.set_axisbelow(True)
    fig.savefig(output / "pos_corpus.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    positions = list(range(len(rows)))
    for label, shift, color in (("ham", -0.19, TEAL), ("spam", 0.19, GOLD)):
        ax.barh([index + shift for index in positions],
                [row[f"{label}_percent"] for row in rows],
                height=0.35, color=color, label=label)
    ax.set(yticks=positions, yticklabels=tags, title="Распределение частей речи по классам",
           xlabel="Доля токенов внутри класса, %", ylabel="UPOS")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.24)
    ax.set_axisbelow(True)
    fig.savefig(output / "pos_by_class.png", dpi=160)
    plt.close(fig)


def draw_dependencies(item, path):
    tokens = [token for token in item["span"] if not token.is_space]
    x_positions = {}
    cursor = 0
    for token in tokens:
        width = max(3.6, len(token.text) + 2)
        x_positions[token.i] = cursor + width / 2
        cursor += width
    arcs = sorted(
        (abs(token.i - token.head.i), token.i, token) for token in tokens
        if token.head.i != token.i and token.head.i in x_positions
    )
    levels = []
    fig, ax = plt.subplots(figsize=(max(7.2, cursor * 0.125), 3.4))
    for _, _, token in arcs:
        source, destination = x_positions[token.head.i], x_positions[token.i]
        left, right = sorted((source, destination))
        level = next((index for index, layer in enumerate(levels)
                      if all(right <= lo or left >= hi for lo, hi in layer)), len(levels))
        if level == len(levels):
            levels.append([])
        levels[level].append((left, right))
        height = 1.25 + level * 0.87
        direction = 1 if destination > source else -1
        start = source + 0.25 * direction
        end = destination - 0.25 * direction
        points = [(start, 0), (start, height), (end, height), (end, 0)]
        curve = PlotPath(points, [PlotPath.MOVETO, *([PlotPath.CURVE4] * 3)])
        color = TEAL if token.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"} else "#64748b"
        ax.add_patch(FancyArrowPatch(path=curve, color=color, arrowstyle="-|>",
                                     mutation_scale=9, linewidth=1))
        ax.text((source + destination) / 2, height * 0.75,
                token.dep_, ha="center", va="center", fontsize=8,
                color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    for token in tokens:
        x = x_positions[token.i]
        is_root = token.dep_ == "ROOT"
        ax.text(x, -0.19, token.text, ha="center", va="top", fontsize=10,
                color=TEAL if is_root else INK, weight="bold" if is_root else "normal")
        ax.text(x, -0.61, token.pos_, ha="center", va="top", fontsize=7.5, color="#475569")
        if is_root:
            ax.text(x, -0.94, "ROOT", ha="center", va="top", fontsize=7, color=TEAL)
    title = f'Дерево {item["id"]} · SMS {item["sms_line"]} · {item["class"]}'
    ax.set_xlim(0, cursor)
    ax.set_ylim(-1.45, max(1.7, 1.4 + len(levels) * 0.75))
    ax.set_title(title, fontsize=12, color=INK, pad=6)
    ax.set_axis_off()
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.87)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def generate_report(output, metrics, pos, pos_errors, pairs, pattern_audit,
                    anaphora, demonstrative_control):
    docs = metrics["documents"]
    totals = metrics["pos_tokens"]
    en_model, ru_model = metrics["models"]["en"], metrics["models"]["ru"]
    lines = [
        "# Лабораторная работа №2",
        "",
        "## Цель и данные",
        "",
        "Цель работы — разметить части речи и морфологические признаки в неформальных "
        "текстах, построить деревья зависимостей, извлечь пары «подлежащее — действие» "
        "и проверить разрешение местоименной анафоры по правилам.",
        "",
        f'Использован исходный SMS Spam Collection из лабораторной №1. Из '
        f'{fmt(metrics["raw_documents"])} записей удалено '
        f'{fmt(metrics["removed_exact_duplicates"])} точных повторов текста. Объём выборки '
        f'составил {fmt(sum(docs.values()))} SMS, из них {fmt(docs["ham"])} `ham` и '
        f'{fmt(docs["spam"])} `spam`. Сохранены регистр, пунктуация и SMS-сокращения. '
        'POS и синтаксис рассчитаны по всему корпусу после удаления повторов без обучения модели.',
        "",
        "[SMS Spam Collection, Almeida и Gómez Hidalgo, UCI, CC BY 4.0]"
        "(https://doi.org/10.24432/C5CC84).",
        "",
        f'Использован spaCy {metrics["spacy"]} с моделями `en_{en_model}` для SMS и '
        f'`ru_{ru_model}` для русскоязычной проверки анафоры. Русские тексты взяты '
        "из тестовой части UD Russian GSD. Каждый фрагмент разобран в исходном виде "
        "со своим самостоятельным контекстом.",
        "",
        "[UD Russian GSD, выпуск 2.17, CC BY-SA 4.0]"
        "(https://github.com/UniversalDependencies/UD_Russian-GSD/tree/r2.17).",
        "",
        "## 1–2. Части речи и ошибки разметки",
        "",
        "В токенной таблице сохранены UPOS, лемма, морфологические признаки и "
        "синтаксическая связь. Для подсчёта частот исключены пробелы и пунктуация. "
        "Числа, символы и сокращения сохранены. Доли вычислены внутри каждого класса.",
        "",
        "$$",
        r"p(t \mid c)=100\,\frac{n_{t,c}}{N_c},\qquad"
        r"\Delta_t=p(t \mid \mathrm{spam})-p(t \mid \mathrm{ham}).",
        "$$",
        "",
        f'Здесь $n_{{t,c}}$ — число токенов с тегом $t$ в классе $c$, а $N_c$ — '
        f'число учтённых токенов. Для `ham` это {fmt(totals["ham"])}, '
        f'для `spam` — {fmt(totals["spam"])}. Разность измеряется в процентных пунктах.',
        "",
        "| UPOS | Всего | В корпусе, % | ham, % | spam, % | Δ, п. п. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in pos[:12]:
        lines.append(
            f'| {row["upos"]} | {fmt(row["count"])} | {fmt(row["percent"], 2)} '
            f'| {fmt(row["ham_percent"], 2)} | {fmt(row["spam_percent"], 2)} '
            f'| {fmt(row["delta_spam_ham_pp"], 2, signed=True)} |'
        )
    lines += [
        "",
        "![Частоты частей речи во всём корпусе](pos_corpus.png)",
        "",
        "![Доли частей речи внутри ham и spam](pos_by_class.png)",
        "",
    ]
    by_tag = {row["upos"]: row for row in pos}
    observations = {
        "ADJ": ("Прилагательные", "типичный рекламный контекст — описание услуги или выигрыша"),
        "VERB": ("Глаголы", "в эту категорию входят действия и побуждения, а вспомогательные "
                 "глаголы spaCy относит к `AUX`"),
        "INTJ": ("Междометия", "формы `Oh` и `Yup` характерны для разговорных реплик"),
        "NUM": ("Числительные", "в SMS с предложениями и инструкциями встречаются "
                "суммы, коды и номера"),
        "PRON": ("Местоимения", "употребляются при обращении и упоминании других "
                 "участников переписки"),
    }
    for tag, (name, explanation) in observations.items():
        if tag in by_tag:
            row = by_tag[tag]
            dominant = "spam" if row["delta_spam_ham_pp"] > 0 else "ham"
            lines.append(f'- **{name} ({tag})** — `ham` {fmt(row["ham_percent"], 2)}%, '
                         f'`spam` {fmt(row["spam_percent"], 2)}%. '
                         f'Абсолютная разница {fmt(abs(row["delta_spam_ham_pp"]), 2)} п. п. '
                         f'в пользу `{dominant}`. {explanation.capitalize()}.')
    lines += ["", "### Ошибки теггера в SMS", ""]
    if pos_errors:
        lines += [
            "Эталон выбран вручную по роли токена в предложении. Примеры иллюстрируют "
            "сбои на характерных формах SMS. Их число зависит от отбора примеров.",
            "",
            "| Строка UCI | Контекст | Токен | Модель → вручную | Причина ошибки |",
            "|---:|---|---|---|---|",
        ]
        for row in pos_errors:
            lines.append(f'| {row["sms_line"]} | {md(row["context"])} | {md(row["word"])} '
                         f'| {row["actual"]} → {row["expected"]} | {md(row["reason"])} |')
    else:
        lines.append("Ручная разметка относится к исходному файлу SMS Spam Collection.")
    lines += [
        "",
        "## 3. Деревья зависимостей",
        "",
        "Из каждого класса выбрано по пять предложений из разных SMS. В выборку "
        "допускались предложения длиной 8–15 токенов без пунктуации и пробелов, "
        "с завершающим знаком и без ссылок или адресов электронной почты. "
        "Сначала отбирались предложения, ближайшие к 11 токенам, затем использовался "
        "хеш текста для воспроизводимого разрешения равенств. Повторяющееся "
        "предложение включалось один раз. Стрелка идёт от "
        "вершины к зависимому токену. У корня стоит `ROOT`.",
        "",
    ]
    for item in metrics["dependencies"]:
        lines += [
            f'**{item["id"]}. SMS {item["sms_line"]}, {item["class"]}, '
            f'{item["length"]} токенов.** {md(item["text"])}',
            "",
            f'![Дерево зависимостей {item["id"]}](dependencies/{item["id"]:02}.png)',
            "",
        ]
    if any(item["sms_line"] == 857 and item["text"].startswith("Just text VIP")
           for item in metrics["dependencies"]):
        lines.extend([
            "В SMS 857 модель помечает корень text как NOUN. По смыслу это "
            "императив «отправьте SMS». Схема сохраняет результат готового парсера "
            "и показывает, как сокращённый контекст влияет на синтаксический разбор.",
            "",
        ])
    lines.extend(pair_section(metrics, pairs, pattern_audit))
    lines.extend(anaphora_section(metrics, anaphora, demonstrative_control))
    leaders = ", ".join(f'`{row["upos"]}`' for row in pos[:3])
    lines.extend([
        "## Вывод",
        "",
        f"В распределении частей речи преобладают {leaders}. "
        "Извлечённые пары компактно описывают действия и участников, "
        "а их тональность определяется по исходному высказыванию. "
        "Морфологическое согласование и ранжирование по дереву помогли "
        "найти больше антецедентов в ручной выборке. Токенная разметка и полные результаты "
        "сохранены в таблицах CSV, агрегаты — в metrics.json.",
    ])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def pair_section(metrics, pairs, pattern_audit):
    counts = metrics["pair_occurrences"]
    lines = [
        "## 4–5. Извлечение пар «подлежащее — действие»",
        "",
        "Для каждого предиката `VERB` или самостоятельного `AUX` функция ищет "
        "непосредственных детей со связью `nsubj`, `nsubjpass` или `nsubj:pass`. "
        "Подлежащим может быть существительное, имя собственное или местоимение. "
        "У однородного предиката без своего подлежащего правило поднимается по `conj`. "
        "Вспомогательные элементы при другом предикате пропускаются. Оба компонента "
        "приводятся к лемме и нижнему регистру. Явное отрицание при самом предикате "
        "считается отдельно, поэтому положительные и отрицательные контексты "
        "могут попадать в одну строку.",
        "",
        f'Извлечено {fmt(sum(counts.values()))} вхождений и '
        f'{fmt(metrics["distinct_pairs"])} различных пар. У `ham` '
        f'{fmt(counts["ham"])} вхождений, у `spam` — {fmt(counts["spam"])}. '
        "Ранжирование отражает общую частоту при разных размерах классов.",
        "",
        "| Место | Подлежащее | Действие | Всего | ham | spam | С отрицанием |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in pairs:
        lines.append(f'| {row["rank"]} | {md(row["subject"])} | {md(row["action"])} '
                     f'| {fmt(row["count"])} | {fmt(row["ham"])} | {fmt(row["spam"])} '
                     f'| {fmt(row["negated"])} |')
    indexed = {(row["subject"], row["action"]): row for row in pairs}
    this_be = indexed.get(("this", "be"))
    you_have = indexed.get(("you", "have"))
    if this_be and you_have and all(counts.values()):
        lines += [
            "",
            "Чтобы сопоставить пары при разном размере классов, я разделил "
            "число их вхождений на общее число извлечённых пар в каждом классе. "
            f'На 1000 пар сочетание `this + be` встречается '
            f'{fmt(1000 * this_be["spam"] / counts["spam"], 1)} раза в `spam` и '
            f'{fmt(1000 * this_be["ham"] / counts["ham"], 1)} в `ham`. Для `you + have` '
            f'соответствующие частоты составили '
            f'{fmt(1000 * you_have["spam"] / counts["spam"], 1)} и '
            f'{fmt(1000 * you_have["ham"] / counts["ham"], 1)}. '
            "Обе конструкции встречаются в рекламных уведомлениях. В обычных SMS "
            "эти же пары могут обозначать бытовые ситуации.",
        ]
    if pattern_audit:
        lines += [
            "",
            "### Проверка пар по контексту",
            "",
            "| Строка UCI | Пара | Исходное предложение | Интерпретация |",
            "|---:|---|---|---|",
        ]
        for row in pattern_audit:
            label = " + ".join(row["pair"])
            lines.append(f'| {row["sms_line"]} | {md(label)} | {md(row["sentence"])} '
                         f'| {md(row["interpretation"])} |')
    lines += [
        "",
        "Пара передаёт участника и действие при корректном синтаксическом разборе. "
        "Для интерпретации тональности нужны объект, модальность и контекст. "
        "Короткие призывы вроде «Call …» часто содержат невыраженное подлежащее. "
        "Такие конструкции дают мало пар даже при высокой информативности для спама. "
        "В корпусе размечен спам, отдельной разметки токсичности нет.",
        "",
    ]
    return lines


def anaphora_section(metrics, anaphora, demonstrative_control):
    lines = [
        "## 6. Правила разрешения анафоры",
        "",
        "В SMS ищутся формы `he`, `she`, `they`, `it`. В русских предложениях "
        "ищутся `он`, `она`, `они`, `это`. Для каждого вхождения берутся "
        "стоящие слева вершины существительных или имён из текущего и двух "
        "предыдущих предложений того же документа. Несовместимые по числу и "
        "по известному роду кандидаты исключаются. В английском род "
        "дополняется небольшим списком слов о людях и типами именованных сущностей. "
        "Форма `they` по умолчанию обрабатывается как множественное число. Служебные "
        "употребления местоимений отсекаются по части речи и синтаксической роли.",
        "",
        "Расстояние в одном предложении равно длине пути между токенами в дереве "
        "без учёта направления дуг. Между предложениями складываются расстояния "
        "до обоих корней и штраф в три ребра за каждые пройденные границы.",
        "",
        "$$",
        r"S = d_{\mathrm{syn}} + \min(d_{\mathrm{tok}}/8,2)"
        r"-1.5I_{\mathrm{subj}}-I_{\mathrm{gender}}+P.",
        "$$",
        "",
        "Выбирается минимальный балл $S$, а при равенстве — ближайшее слева "
        "слово. $I_{\\mathrm{subj}}$ отмечает подлежащее, $I_{\\mathrm{gender}}$ — "
        "известный совпадающий род. Роль подлежащего может наследоваться от "
        "именной вершины при приложении. Штраф $P$ складывается из 0,5 при неизвестном "
        "числе и 3 для временных обозначений. Для английского учитываются признаки "
        "упоминания человека. Их отсутствие добавляет 2,5 для `he` и `she` (ещё 1 при "
        "ряде других типов сущностей), а присутствие добавляет 3 для `it`. "
        "При замене в русском тексте pymorphy3 согласует падеж словоформы "
        "с падежом местоимения. В английском для нарицательных имён по возможности "
        "сохраняется определитель. При отсутствии кандидата текст сохраняется в исходном виде.",
        "",
        "### Результаты ручной проверки",
        "",
        "Базовое правило выбирает ближайшую слева именную вершину в том же окне "
        "контекста. Сравнивается позиция предсказанного антецедента. Для примеров "
        "без доступного одиночного именного антецедента верным считается отсутствие "
        "замены. Выборка подобрана для проверки разных форм и ситуаций.",
        "",
        "| Язык | Вхождений форм | Замен | Ручная выборка | Правило | Базовое правило |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lang, name in (("en", "SMS, английский"), ("ru", "UD Russian GSD")):
        stats = metrics["coreference"][lang]
        audit = stats["audit"]
        count = audit["occurrences"]
        prefix = f'| {name} | {fmt(stats["found"])} | {fmt(stats["replaced"])} | {count} |'
        scores = f' {audit["correct"]}/{count} | {audit["baseline_correct"]}/{count} |'
        lines.append(prefix + (scores if count else " — | — |"))
    lines += [
        "",
        "| Источник | Форма | До замены | После замены | Ручная интерпретация |",
        "|---|---|---|---|---|",
    ]
    shown = Counter()
    for row in anaphora:
        inflected = (row["language"] == "ru" and row["correct"] and row["replacement"]
                     and row["replacement"].casefold() != row["antecedent"].casefold())
        key = (row["language"], row["form"], row["correct"], inflected)
        if shown[key] or (not row["gold"] and not row["replacement"]
                          and row["language"] == "en"):
            continue
        shown[key] += 1
        prefix = "SMS " if row["language"] == "en" else ""
        lines.append(f'| {prefix}{row["source_id"]} | {md(row["pronoun"])} '
                     f'| {md(row["original"])} | {md(row["changed"])} '
                     f'| {md(row["interpretation"])} |')
    lines += [
        "",
        "В контрольном примере с однозначным именным референтом "
        f'«{demonstrative_control["context"]}» результат подстановки — '
        f'«{demonstrative_control["changed"]}». Пример составлен отдельно '
        "и не включён в метрики.",
        "",
        "Синтаксическая близость не всегда совпадает со смысловой. Выбор "
        "одной именной вершины ограничивает обработку ссылок на группу людей "
        "или на целое событие. Разговорные сокращения влияют и на разметку, "
        "и на доступность кандидатов. Частота замен характеризует срабатывание "
        "правила, а точность оценивается только на вручную проверенных случаях.",
        "",
    ]
    return lines

