import json
import re
from pathlib import Path

INPUT = Path("data/summary_candidates.jsonl")
OUTPUT = Path("data/summary_candidates_with_refs.jsonl")


DOMAIN_KEYWORDS = [
    "procurement",
    "contract",
    "acquisition",
    "defence",
    "defense",
    "ministry",
    "government",
    "armed forces",
    "indian army",
    "indian navy",
    "indian air force",
    "vendor",
    "supplier",
    "equipment",
    "policy",
    "procedure",
    "approval",
    "tender",
    "lease",
    "indigenous",
    "make in india",
]


def clean_sentence(sentence):
    sentence = re.sub(r"\s+", " ", sentence).strip()

    # Remove obvious PDF artifacts
    sentence = re.sub(r"^\s*Page\s+\d+\s*$", "", sentence, flags=re.I)
    sentence = re.sub(r"^\s*Article\s+\d+.*?:\s*", "", sentence, flags=re.I)

    return sentence.strip()


def split_sentences(text):
    # Basic sentence splitting suitable for this starter dataset
    sentences = re.split(r"(?<=[.!?])\s+", text)

    cleaned = []

    for sentence in sentences:
        sentence = clean_sentence(sentence)

        if len(sentence.split()) < 8:
            continue

        if len(sentence.split()) > 100:
            continue

        cleaned.append(sentence)

    return cleaned


def score_sentence(sentence, position):
    text = sentence.lower()

    score = 0

    # Domain relevance
    for keyword in DOMAIN_KEYWORDS:
        if keyword in text:
            score += 2

    # Prefer sentences appearing earlier in the passage
    score += max(0, 5 - position * 0.25)

    # Prefer reasonably sized sentences
    word_count = len(sentence.split())

    if 15 <= word_count <= 45:
        score += 2

    return score


def create_summary(passage):
    sentences = split_sentences(passage)

    if not sentences:
        return ""

    scored = []

    for i, sentence in enumerate(sentences):
        score = score_sentence(sentence, i)
        scored.append((score, i, sentence))

    # Select highest-scoring sentences
    scored.sort(reverse=True)

    selected = []
    total_words = 0

    for _, index, sentence in scored:
        words = len(sentence.split())

        if total_words + words > 110:
            continue

        selected.append((index, sentence))
        total_words += words

        if total_words >= 80:
            break

    # Restore original order
    selected.sort(key=lambda x: x[0])

    summary = " ".join(sentence for _, sentence in selected)

    return summary


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT}"
        )

    records = []

    with INPUT.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            records.append(json.loads(line))

    output_records = []

    for record in records:
        passage = record.get("passage", "")

        summary = create_summary(passage)

        new_record = dict(record)
        new_record["reference_summary"] = summary

        output_records.append(new_record)

    with OUTPUT.open("w", encoding="utf-8") as f:
        for record in output_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Created: {OUTPUT}")
    print(f"Examples processed: {len(output_records)}")

    non_empty = sum(
        1 for r in output_records
        if r.get("reference_summary", "").strip()
    )

    print(f"Non-empty reference summaries: {non_empty}")


if __name__ == "__main__":
    main()