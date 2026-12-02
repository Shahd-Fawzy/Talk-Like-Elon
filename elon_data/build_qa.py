"""
Build the Talk Like Elon Q&A dataset (Role 2).

Input : the folder produced by Role 1 (clean/ + metadata.csv)
Output: data/elon_qa.json      - all kept pairs with a "split" field
        data/dataset_stats.json - counts after every step + split file lists

Run from the repository root:
    python scripts/build_qa.py --input elon_data --output data
"""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- settings
SEED = 42
MIN_ANSWER_WORDS = 15          # drops "Yeah.", "Yes.", "Thanks for having me."
MAX_ANSWER_WORDS = 350         # longer answers are cut at a sentence boundary
MIN_QUESTION_WORDS = 3         # drops "Right.", "Wow." etc.
MAX_QUESTION_CHARS = 1500      # API allows 2000; keep the end of long questions
VAL_SHARE = 0.10               # share of pairs, approximately
TEST_SHARE = 0.10

# Stage directions written by the transcriber, e.g. "[cheers from the audience]",
# "(singing)", "(knocks on the table)". Normal brackets like "(TWh)" are kept.
STAGE_WORDS = (
    "cheer|laugh|applause|audience|inaudible|crosstalk|singing|knocks|"
    "honking|on stage|addresses|asking|to the team|music|pause"
)
STAGE_PATTERN = re.compile(
    rf"[\[\(][^\]\)]*(?:{STAGE_WORDS})[^\]\)]*[\]\)]", re.IGNORECASE
)


# ---------------------------------------------------------------- helpers
def clean_text(text):
    text = STAGE_PATTERN.sub("", text)
    text = text.replace("…", "...")
    text = re.sub(r"[„“”«»]", '"', text)
    text = re.sub(r"[‚‘’]", "'", text)
    text = re.sub(r",\s*([?!])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.?!])", r"\1", text)
    return text.strip()


def word_count(text):
    return len(text.split())


def split_sentences(text):
    return re.split(r"(?<=[.?!])\s+", text)


def cut_answer(answer):
    """Keep whole sentences up to MAX_ANSWER_WORDS."""
    if word_count(answer) <= MAX_ANSWER_WORDS:
        return answer, False
    kept = []
    for sentence in split_sentences(answer):
        if word_count(" ".join(kept + [sentence])) > MAX_ANSWER_WORDS:
            break
        kept.append(sentence)
    if not kept:  # one giant sentence: hard cut
        kept = [" ".join(answer.split()[:MAX_ANSWER_WORDS])]
    return " ".join(kept), True


def cut_question(question):
    """Keep the last sentences of a long question (the actual question is at the end)."""
    if len(question) <= MAX_QUESTION_CHARS:
        return question
    kept = []
    for sentence in reversed(split_sentences(question)):
        if len(" ".join([sentence] + kept)) > MAX_QUESTION_CHARS:
            break
        kept.insert(0, sentence)
    return " ".join(kept) if kept else question[-MAX_QUESTION_CHARS:]


def normalise(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def read_turns(path):
    turns = []
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        block = block.strip()
        if block.startswith("ELON:"):
            turns.append(("ELON", block[len("ELON:"):]))
        elif block.startswith("INTERVIEWER:"):
            turns.append(("INTERVIEWER", block[len("INTERVIEWER:"):]))
    return turns


# ---------------------------------------------------------------- main steps
def select_files(metadata_path):
    rows = list(csv.DictReader(open(metadata_path, encoding="utf-8")))
    kept, dropped = [], []
    for row in rows:
        if row["suggested_drop"] == "yes":
            dropped.append((row["file"], "duplicate of " + row["contained_in"]))
        elif row["kind"] == "monologue":
            dropped.append((row["file"], "monologue (no questions)"))
        else:
            kept.append(row)
    return kept, dropped


def extract_pairs(files, clean_dir):
    counts = Counter()
    pairs = []
    seen_answers = set()
    for row in files:
        turns = read_turns(clean_dir / row["file"])
        for (speaker_a, text_a), (speaker_b, text_b) in zip(turns, turns[1:]):
            if speaker_a != "INTERVIEWER" or speaker_b != "ELON":
                continue
            counts["1_raw_pairs"] += 1
            question = clean_text(text_a)
            answer = clean_text(text_b)

            if word_count(answer) < MIN_ANSWER_WORDS:
                counts["drop_short_answer"] += 1
                continue
            if word_count(question) < MIN_QUESTION_WORDS:
                counts["drop_short_question"] += 1
                continue
            key = normalise(answer)
            if key in seen_answers:
                counts["drop_duplicate"] += 1
                continue
            seen_answers.add(key)

            answer, was_cut = cut_answer(answer)
            question = cut_question(question)
            counts["answers_truncated"] += was_cut
            pairs.append({
                "question": question,
                "answer": answer,
                "source": row["file"],
                "title": row["title"],
                "kind": row["kind"],
            })
    counts["2_kept_pairs"] = len(pairs)
    return pairs, counts


# Files that are parts of one long conversation must stay in the same split.
SERIES = {
    "lex_fridman_iii": r"lex-fridman.*(podcast|ai-podcast)-iii",
    "ron_baron": r"ron-baron",
    "ted_2022": r"ted-interview-2022",
    "third_row": r"third-row-tesla-podcast",
}


# Labelled "interview" but really a presentation: the other speaker presents
# slides instead of asking questions, so it stays in train only.
NOT_FOR_EVAL = ("master-plan-3",)


def group_of(file):
    for name, pattern in SERIES.items():
        if re.search(pattern, file):
            return name
    return file


def split_by_interview(pairs):
    """Whole interviews go to one split. Val/test use only clean 1-on-1
    interviews so the evaluation questions are real interviewer questions."""
    pairs_per_group = Counter(group_of(p["source"]) for p in pairs)
    kinds = {}
    for p in pairs:
        kinds.setdefault(group_of(p["source"]), set()).add(p["kind"])
    total = len(pairs)

    candidates = sorted(
        g for g in pairs_per_group
        if kinds[g] == {"interview"} and not any(x in g for x in NOT_FOR_EVAL)
    )
    random.Random(SEED).shuffle(candidates)

    split_of_group = {g: "train" for g in pairs_per_group}
    targets = {"test": TEST_SHARE * total, "val": VAL_SHARE * total}
    filled = {"test": 0, "val": 0}
    for group in candidates:
        size = pairs_per_group[group]
        if size > 0.08 * total:      # keep big interviews (e.g. Joe Rogan) in train
            continue
        for split in ("test", "val"):
            if filled[split] + size <= targets[split] * 1.15:
                split_of_group[group] = split
                filled[split] += size
                break
        if all(filled[s] >= targets[s] * 0.9 for s in targets):
            break

    split_of = {p["source"]: split_of_group[group_of(p["source"])] for p in pairs}
    for p in pairs:
        p["split"] = split_of[p["source"]]
    return split_of


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Role 1 folder (clean/, metadata.csv)")
    parser.add_argument("--output", default="data")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    files, dropped_files = select_files(input_dir / "metadata.csv")
    pairs, counts = extract_pairs(files, input_dir / "clean")
    split_of = split_by_interview(pairs)

    order = {"train": 0, "val": 1, "test": 2}
    pairs.sort(key=lambda p: (order[p["split"]], p["source"]))
    dataset = [
        {"id": i, "question": p["question"], "answer": p["answer"],
         "source": p["source"], "split": p["split"]}
        for i, p in enumerate(pairs, start=1)
    ]
    (output_dir / "elon_qa.json").write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    split_sizes = Counter(p["split"] for p in dataset)
    stats = {
        "settings": {
            "seed": SEED, "min_answer_words": MIN_ANSWER_WORDS,
            "max_answer_words": MAX_ANSWER_WORDS,
            "min_question_words": MIN_QUESTION_WORDS,
            "max_question_chars": MAX_QUESTION_CHARS,
        },
        "files_used": len(files),
        "files_dropped": [{"file": f, "reason": r} for f, r in dropped_files],
        "pair_counts": dict(sorted(counts.items())),
        "split_pairs": {s: split_sizes[s] for s in ("train", "val", "test")},
        "split_files": {
            s: sorted(f for f, sp in split_of.items() if sp == s)
            for s in ("train", "val", "test")
        },
        "answer_words": {
            "mean": round(sum(word_count(p["answer"]) for p in dataset) / len(dataset), 1),
            "median": sorted(word_count(p["answer"]) for p in dataset)[len(dataset) // 2],
        },
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: stats[k] for k in ("files_used", "pair_counts", "split_pairs", "answer_words")}, indent=2))
    for s in ("val", "test"):
        print(s, "files:", *stats["split_files"][s], sep="\n  ")


if __name__ == "__main__":
    main()
