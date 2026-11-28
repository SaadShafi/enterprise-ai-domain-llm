"""Build a clean instruction dataset: PII scrubbing, de-duplication, quality filters, split."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a helpful, accurate banking support assistant. Answer briefly. "
    "Never ask for or reveal PINs, OTPs or passwords."
)

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?:\+92|0)3\d{2}[- ]?\d{7}")
CNIC = re.compile(r"\b\d{5}-?\d{7}-?\d\b")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def luhn_valid(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    total = sum(
        d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits)
    )
    return len(digits) >= 13 and total % 10 == 0


def scrub_pii(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE.sub("[PHONE]", text)
    text = CNIC.sub("[CNIC]", text)
    return CARD.sub(lambda m: "[CARD]" if luhn_valid(m.group()) else m.group(), text)


def _shingles(text: str, n: int = 3) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(max(len(words) - n + 1, 1))}


def jaccard(a: str, b: str) -> float:
    sa, sb = _shingles(a), _shingles(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


@dataclass(frozen=True)
class Example:
    question: str
    answer: str

    def to_chat(self) -> dict[str, list[dict[str, str]]]:
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.question},
                {"role": "assistant", "content": self.answer},
            ]
        }


@dataclass
class BuildReport:
    read: int
    pii_scrubbed: int
    duplicates_removed: int
    filtered_low_quality: int
    train: int
    validation: int


def load_jsonl(path: Path | None = None) -> list[Example]:
    if path is None:
        text = resources.files("domainllm.data").joinpath("faq.jsonl").read_text(encoding="utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return [Example(**json.loads(line)) for line in text.splitlines() if line.strip()]


def build(
    examples: Iterable[Example], near_duplicate: float = 0.8, val_fraction: float = 0.2
) -> tuple[list[Example], list[Example], BuildReport]:
    examples = list(examples)
    kept: list[Example] = []
    scrubbed = dupes = low_quality = 0
    for ex in examples:
        q, a = scrub_pii(ex.question.strip()), scrub_pii(ex.answer.strip())
        if (q, a) != (ex.question.strip(), ex.answer.strip()):
            scrubbed += 1
        if len(q) < 8 or len(a.split()) < 4:
            low_quality += 1
            continue
        if any(jaccard(q, k.question) >= near_duplicate for k in kept):
            dupes += 1
            continue
        kept.append(Example(q, a))
    train: list[Example] = []
    val: list[Example] = []
    for ex in kept:
        bucket = int(hashlib.sha256(ex.question.lower().encode()).hexdigest(), 16) % 100
        (val if bucket < val_fraction * 100 else train).append(ex)
    return (
        train,
        val,
        BuildReport(len(examples), scrubbed, dupes, low_quality, len(train), len(val)),
    )


def write_chat_jsonl(examples: Iterable[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_chat(), ensure_ascii=False) + "\n")
