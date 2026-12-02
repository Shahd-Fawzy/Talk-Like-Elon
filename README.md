# Talk Like Elon

**AI Platforms – Fall 2026 · Alexandria University**

A small language model that answers questions in the style of Elon Musk. We build our own Q&A dataset from his interviews, fine-tune an open model with Unsloth (LoRA), quantize it to 4-bit GGUF, publish it on Hugging Face, and serve it with FastAPI in GitHub Codespaces behind a simple web UI.

## Repository structure

```
Talk-Like-Elon/
├── elon_data/                 Part 1 – collected and cleaned transcripts
│   ├── clean/                 56 cleaned transcripts (.txt)
│   ├── metadata.csv           one row per transcript
│   ├── links.txt              source URLs
│   ├── excluded.txt           transcripts removed during collection
│   └── build_qa.py            Part 2 – builds the Q&A dataset
├── data/                      Part 2 – final dataset
│   ├── elon_qa.json           1,176 Q&A pairs with train / val / test split
│   └── dataset_stats.json     counts after each step + split file lists
├── notebook.ipynb             Part 3 – fine-tuning (to be added)
├── app/                       Part 6 – FastAPI service (to be added)
├── ui/                        Part 7 – web interface (to be added)
├── .devcontainer/             Part 5 – Codespaces setup
├── requirements.txt
└── report.pdf                 final report (to be added)
```

---

## Part 1 – Data collection and cleaning

**Source:** interview transcripts from elon-musk-interviews.com (English posts only). The URLs of all collected pages are in `elon_data/links.txt`.

**What was done**
1. Downloaded the HTML page of every English transcript.
2. Extracted the transcript text and removed HTML, timestamps and page noise.
3. Normalised the speaker labels: every turn starts with `ELON:` or `INTERVIEWER:`. Turns are separated by a blank line.
4. Saved one cleaned `.txt` file per transcript in `elon_data/clean/`.
5. Removed 1 transcript in which Elon never speaks (Tesla AI Day – The Presentation II), listed in `excluded.txt`.

**Result**

| | |
|---|---|
| Transcripts | 56 |
| Total words | 299,180 |
| Words spoken by Elon | 186,860 |

**`metadata.csv` columns**

| Column | Meaning |
|---|---|
| `file`, `title`, `url` | transcript file, page title, source link |
| `turns`, `total_words`, `elon_words` | size of the transcript |
| `speakers`, `other_speakers` | who speaks in it |
| `kind` | `interview` (37) – one interviewer, best for Q&A · `multi_speaker` (14) – several people, noisier · `monologue` (5) – speech, no questions |
| `suggested_drop` | `yes` for 16 files that are duplicates of a longer version (Joe Rogan parts, Battery Day parts, Khan Academy, CodeCon II). Nothing was deleted. |
| `contained_in` | the longer file that contains the duplicate |

Example of a cleaned transcript:

```
INTERVIEWER: How should someone figure out how they can be most useful?

ELON: Whatever this thing is that you're trying to create, what would be the
utility delta compared to the current state of the art, times, how many people
it would affect. ...
```

---

## Part 2 – Q&A dataset

**Output:** `data/elon_qa.json` – 1,176 question/answer pairs.

### How to rebuild it

From the repository root:

```bash
python elon_data/build_qa.py --input elon_data --output data
```

It uses only the Python standard library. The result is the same every time (fixed seed 42).

### Steps

1. **Choose files.** Start from the 56 transcripts and drop 16 duplicates (`suggested_drop = yes`) and 4 monologues. **36 files remain.**
2. **Build pairs.** Every `INTERVIEWER:` turn directly followed by an `ELON:` turn becomes one pair (question = interviewer, answer = Elon).
3. **Clean.**
   - Remove stage directions such as `[cheers from the audience]` and `(singing)`. Normal brackets like `(TWh)` are kept.
   - Normalise quote marks and spaces.
4. **Filter.**

   | Step | Pairs |
   |---|---|
   | Raw interviewer → Elon pairs | 2,383 |
   | Answer under 15 words ("Yeah.", "Yes.") | −1,123 |
   | Question under 3 words | −84 |
   | Duplicate answers | 0 |
   | **Final** | **1,176** |

5. **Limit length.**
   - Answers over 350 words are cut at a sentence boundary (30 answers), because the API generates at most 512 tokens.
   - Questions over 1,500 characters keep their last sentences, where the real question usually is. The API limit is 2,000 characters.
6. **Split by interview, not randomly.** All pairs from one interview go to the same split. Multi-part conversations (Lex Fridman III, Ron Baron I & II, TED 2022, Third Row) stay together. This prevents near-identical pairs from the same conversation appearing in both training and test.
   - Validation and test use only 1-on-1 interviews.
   - Very large interviews (Joe Rogan) and the Master Plan 3 presentation stay in train.

### Split

| Split | Pairs | Interviews |
|---|---|---|
| train | 930 (79%) | 23 files |
| val | 117 (10%) | Lex Fridman I & II, Chinese TV 2015, WSJ 2021 |
| test | 129 (11%) | Sandy Munro, Sam Altman, Everyday Astronaut, World Internet Conference 2021, TIME Person of the Year, Giga Berlin, Ron Baron I & II, WGS 2023 |

The full file lists are in `data/dataset_stats.json`. Answer length: mean 90 words, median 64.

### Format

```json
{
  "id": 1082,
  "question": "How should someone figure out how they can be most useful?",
  "answer": "Whatever this thing is that you're trying to create, what would be the utility delta ...",
  "source": "2021_03_10_elon-musk-on-how-to-build-the-future-interview-with-sam-altman-english.txt",
  "split": "test"
}
```

### How the next parts use it

- **Fine-tuning:** train on `split == "train"` and use `split == "val"` for validation loss. Put `question` in the user turn and `answer` in the assistant turn.
- **Evaluation:** use only `split == "test"`. The test set is never used for training or tuning.

### Known limitations

- Some interviewer turns are comments rather than questions (e.g. "The area under the curve.").
- In a few places the source transcript gives part of Elon's speech to the interviewer.
- In multi-speaker files, `INTERVIEWER` covers several different people.

These pairs were kept to preserve the dataset size. Validation and test avoid most of them by using only 1-on-1 interviews.
