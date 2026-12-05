"""Text normalisation shared by the dialogue bench and the ARM run.

Stdlib only: the ARM scorer imports it on a bare board where pyannote/torch are not installed,
and must score exactly like `dialogue_bench.py` so the Pi numbers sit next to the Mac ones.
"""

from __future__ import annotations

import re

# Orthographic variants that are not recognition errors (British/American, ё/е, translit).
SPELLING = {
    "honoured": "honored", "neighbours": "neighbors", "stepanovitch": "stepanovich",
    "vassilevitch": "vasilievich", "vassilievitch": "vasilievich", "vasilyevich": "vasilievich",
    "vassilievich": "vasilievich", "natalya": "natalia", "chubukov": "chubukov", "dr": "doctor",
}


# Numbers are spoken as words in the references, engines write them however they like.
# Formatting is not a recognition error, so a spoken form is swapped for the written form
# the hypothesis actually used (when it used one of these). A wrong number still counts.
NUMBER_FORMS: list[tuple[str, list[str]]] = [
    ("nineteen eighty seven", ["1987"]), ("fourteenth", ["14th", "14"]), ("nine fifteen", ["9 15", "915"]),
    ("half past three", ["3 30", "330"]), ("ten minutes", ["10 minutes"]), ("forty people", ["40 people"]),
    ("forty years", ["40 years"]), ("eighteen thousand dollars", ["18000 dollars", "18000"]),
    ("eleven weeks", ["11 weeks"]), ("three months", ["3 months"]), ("third month", ["3rd month"]),
    ("three hundred years", ["300 years"]), ("doctor", ["dr"]),
    ("one hundred million", ["100 million", "100000000"]),
    ("четыре семь два девять ноль один", ["4 7 2 9 0 1", "472901", "47 29 01", "472 901"]),
    ("сто двенадцать", ["112"]), ("третий подъезд", ["3 подъезд", "3й подъезд", "3 й подъезд"]),
    ("с десяти до двух", ["с 10 до 2", "с 10 до 14", "с 10 00 до 14 00", "с 10 00 до 2"]),
    ("тысяч двадцать", ["тысяч 20", "20 тысяч", "20000"]), ("пять дней", ["5 дней"]),
    ("одиннадцать вечера", ["11 вечера", "23 00"]), ("на троих", ["на 3х", "на 3 х", "на 3"]),
    ("на двоих", ["на 2х", "на 2 х", "на 2"]), ("пару дней", ["2 дня"]),
    ("триста лет", ["300 лет"]), ("триста рублей", ["300 рублей"]), ("пять десятин", ["5 десятин"]),
    ("лет сорок", ["лет 40", "40 лет"]), ("десять минут", ["10 минут"]),
]


def align_number_forms(ref: str, hyp: str) -> str:
    padded_hyp = f" {hyp} "
    for spoken, written in NUMBER_FORMS:
        if f" {spoken} " not in f" {ref} ":
            continue
        for form in written:
            if f" {form} " in padded_hyp:
                ref = f" {ref} ".replace(f" {spoken} ", f" {form} ", 1).strip()
                break
    return ref


# Hesitation sounds: some engines keep them, transcripts and the hearing record drop them.
# Same rule as the Whisper English normalizer, so spontaneous speech is not scored on "uh".
FILLERS = {"um", "uh", "uhm", "hmm", "mm", "mhm", "er", "erm", "ah", "эм", "мм", "ээ"}


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е").replace("—", " ").replace("–", " ")
    words = re.sub(r"[^\w\s-]", " ", text).replace("-", " ").split()
    return " ".join(SPELLING.get(w, w) for w in words if w not in FILLERS)
