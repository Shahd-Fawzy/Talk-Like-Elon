# Talk Like Elon

**AI Platforms – Fall 2026 · Alexandria University**
Professor: Dr. Yasser Foad · TA: Ahmed Yousri

A small language model that answers questions in the style of Elon Musk. We built our own Q&A dataset from his interviews, fine-tuned `Llama-3.2-3B-Instruct` with Unsloth (LoRA), quantized it to a 4-bit GGUF (`Q4_K_M`), published it on Hugging Face, and serve it on CPU with FastAPI in GitHub Codespaces behind a plain web UI.

**Model on Hugging Face:** [adhamgom3a/Llama-3.2-3B-Talk-Like-Elon-GGUF](https://huggingface.co/adhamgom3a/Llama-3.2-3B-Talk-Like-Elon-GGUF) (`talk-like-elon-Q4_K_M.gguf`, 1.88 GB)

```
interviews ──► cleaned transcripts ──► 1,176 Q&A pairs ──► LoRA fine-tune (T4 GPU)
                                                                  │
   Web UI ◄── FastAPI /chat (CPU, llama.cpp) ◄── Hugging Face ◄── merge + GGUF Q4_K_M
```

> **Disclaimer.** This is a student project. The model imitates a real person and can invent facts, opinions and quotes. It is not affiliated with Elon Musk, and nothing it writes is something he actually said.

---

## Contents

- [Quick start](#quick-start)
- [Repository structure](#repository-structure)
- [Part 1 – Data collection and cleaning](#part-1--data-collection-and-cleaning)
- [Part 2 – Q&A dataset](#part-2--qa-dataset)
- [Part 3 – Base model choice and fine-tuning](#part-3--base-model-choice-and-fine-tuning)
- [Part 4 – Evaluation: base vs fine-tuned](#part-4--evaluation-base-vs-fine-tuned)
- [Part 5 – Quantization and Hugging Face](#part-5--quantization-and-hugging-face)
- [Part 6 – FastAPI service](#part-6--fastapi-service)
- [Part 7 – Web UI](#part-7--web-ui)
- [Team](#team)
- [Limitations and ethics](#limitations-and-ethics)

---

## Quick start

### In GitHub Codespaces (recommended)

1. **Code → Codespaces → Create codespace on main.** The dev container (`.devcontainer/devcontainer.json`) installs Python 3.11, `cmake`, `build-essential` and `requirements.txt`. Building `llama-cpp-python` takes a few minutes.
2. Start the API from the repository root:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
   On the first start the GGUF file (~1.9 GB) is downloaded from Hugging Face into the local HF cache. Later starts reuse it.
3. In the **Ports** tab, set port 8000 to **Public**.
4. Open `https://<codespace>-8000.app.github.dev/`. It redirects to the UI at `/ui/`. The interactive API docs are at `/docs`.

### Locally

Use **Python 3.10–3.12**. Prebuilt CPU packages of `llama-cpp-python` exist for these versions; with newer Python, pip tries to compile it from source.

**Linux / macOS (bash)**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The extra index provides a prebuilt `llama-cpp-python`, so no C++ compiler is needed. If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. You can also skip activation and call `.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000` directly.

Then open <http://localhost:8000/>.

### Try the API

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Why should humanity become multiplanetary?", "max_new_tokens": 128, "temperature": 0.7, "seed": 42}'
```

---

## Repository structure

```
Talk-Like-Elon/
├── elon_data/                       Part 1 – collected and cleaned transcripts
│   ├── clean/                       56 cleaned transcripts (.txt)
│   ├── metadata.csv                 one row per transcript
│   ├── links.txt                    source URLs
│   ├── excluded.txt                 transcripts removed during collection
│   └── build_qa.py                  Part 2 – builds the Q&A dataset
├── data/                            Part 2 – final dataset
│   ├── elon_qa.json                 1,176 Q&A pairs with train / val / test split
│   └── dataset_stats.json           counts after each step + split file lists
├── notebook.ipynb                   Parts 3–5 – base model choice, LoRA fine-tuning, evaluation,
│                                    Q4_K_M evaluation, HF upload (Kaggle)
├── app/                             Part 6 – FastAPI service
│   ├── main.py                      /health, /chat, serves the UI at /ui/
│   └── config.py                    model repo, system prompt, inference settings
├── ui/                              Part 7 – web interface (plain HTML/CSS/JS)
│   ├── index.html
│   ├── app.js
│   ├── config.js                    API URL and request timeout
│   └── style.css
├── .devcontainer/devcontainer.json  Codespaces setup
├── requirements.txt                 API dependencies
└── report.pdf                       final technical report
```

Model weights (`*.gguf`, `*.safetensors`, …) are not stored in Git. The API downloads the GGUF from Hugging Face at startup.

---

## Part 1 – Data collection and cleaning

**Source:** interview transcripts from elon-musk-interviews.com (English posts only, 2013–2023). The URLs of all collected pages are in `elon_data/links.txt`.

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

- **Fine-tuning** trains on `split == "train"` and uses `split == "val"` for validation loss and model selection.
- **Evaluation** uses only `split == "test"`. The test set is never used for training or tuning.

### Known limitations

- Some interviewer turns are comments rather than questions (e.g. "The area under the curve.").
- In a few places the source transcript gives part of Elon's speech to the interviewer.
- In multi-speaker files, `INTERVIEWER` covers several different people.

These pairs were kept to preserve the dataset size. Validation and test avoid most of them by using only 1-on-1 interviews.

---

## Part 3 – Base model choice and fine-tuning

**Notebook:** `notebook.ipynb`, Part 1 (sections 1–7). The whole project uses this one notebook:

| Notebook part | Sections | README |
|---|---|---|
| Part 1 – Base model and fine-tuning | 1–7 | Part 3 |
| Part 2 – Evaluation: base vs fine-tuned | 8–14 | Part 4 |
| Part 3 – Quantization (Q4_K_M) | 15–28 | Part 5 |

Run it on **Kaggle** with accelerator **GPU T4 x2** (only one GPU is used) and Internet on. It downloads `data/elon_qa.json` from this repository. Sections 15–28 also need an earlier quantization run attached as input, and an `HF_TOKEN` secret for the upload (see Part 5).

### System prompt

The same prompt is used in training, evaluation, quantization and the API (`app/config.py`):

> You are Elon Musk answering an interview question. Answer in his voice: direct, technical, optimistic about the future, with first-principles reasoning and an occasional dry joke.

### Choosing the base model

Three instruction-tuned models (1B–3B) were loaded in 4-bit and answered the same 5 held-out test questions (one per interview, greedy decoding, max 128 new tokens, Tesla T4).

| Model | Peak GPU memory | Seconds / answer | Tokens / second |
|---|---|---|---|
| Llama-3.2-1B-Instruct | 1.11 GB | 2.32 | 52.5 |
| **Llama-3.2-3B-Instruct** ✔ | **2.35 GB** | **2.88** | **44.4** |
| Qwen2.5-3B-Instruct | 2.29 GB | 2.56 | 46.2 |

**Choice: `unsloth/Llama-3.2-3B-Instruct`.**
- It stays in character best: it speaks in the first person, gets to the point and refers to Elon's own projects.
- Qwen-3B sounds like a general assistant ("Hey there!", bold numbered lists, questions back to the interviewer).
- Llama-1B produces nonsense and false statements, so its speed advantage does not help.
- Its Q4_K_M GGUF is about 2 GB, small enough for a Codespaces CPU.

### LoRA fine-tuning

Three LoRA settings were trained on the 930 training pairs and compared **on the validation set only**.

Shared settings: 4-bit base, Llama 3.1 chat template, LoRA on `q/k/v/o/gate/up/down_proj`, dropout 0, batch 2 × 4 gradient accumulation (effective 8), **1 epoch (117 steps)**, linear schedule with 10 warmup steps, 8-bit AdamW, weight decay 0.01, max sequence length 2048, **loss on Elon's answers only** (`train_on_responses_only`).

| Setting | Rank / alpha | LR | Minutes | Train loss | Val loss | Val word-overlap F1 | Val answers that loop |
|---|---|---|---|---|---|---|---|
| A | 16 / 16 | 2e-4 | 5.9 | 2.6369 | 2.4592 | 0.271 | 0 |
| **B** ✔ | **32 / 32** | **2e-4** | **5.4** | **2.6226** | **2.4510** | **0.277** | **0** |
| C | 16 / 16 | 1e-4 | 5.6 | 2.6675 | 2.4774 | 0.252 | 0 |

**Selection rule (fixed before looking at the test set):** among settings with no looping answers, take the lowest validation loss. If two are within 0.01, take the higher word-overlap F1. **Setting B was chosen** (48.6M trainable parameters, 1.49% of the model; peak GPU memory 11.2 GB).

**Why 1 epoch and a repetition penalty.** A first run with 2 epochs plateaued after epoch 1 (val loss 2.53 → 2.45, then flat). Without a penalty, 52 of 129 fine-tuned test answers repeated the same sentence 3+ times. With 1 epoch and `repetition_penalty = 1.15` that dropped to 0. The same penalty is used in the API.

**Outputs** (Kaggle `/kaggle/working`): `elon_lora/` (chosen adapter + tokenizer), `lora_<setting>/` (adapter of each setting), `training_summary.json`, `variant_comparison.{json,csv}`, `base_model_results.json`, `base_model_summary.csv`, `loss_curve.png`, `validation_loss_by_setting.png`.

---

## Part 4 – Evaluation: base vs fine-tuned

**Notebook:** `notebook.ipynb`, Part 2 (sections 8–14). All **129 test questions** are answered twice by the same loaded model: once with the LoRA adapter switched off (base) and once with it on (fine-tuned). Greedy decoding, 256 new tokens, penalty 1.15.

### Automatic measures

Every answer is compared with Elon's real answer to the same question.

| Measure | Base | Fine-tuned | Real Elon |
|---|---|---|---|
| Word-overlap F1 with real answer ↑ | 0.185 | **0.245** | – |
| Meaning similarity (`all-MiniLM-L6-v2` cosine) ↑ | **0.354** | 0.289 | – |
| Average answer length (words) | 182.9 | 112.5 | 120.8 |
| Filler words per 100 words ("you know", "I mean", …) | 0.75 | 3.46 | 2.95 |
| Answers with stage directions ("(laughs)") | 75 | **0** | 0 |
| Answers with markdown lists | 9 | **0** | 0 |
| Answers that loop | 0 | 0 | – |
| Answers cut off at the token limit | 79 | **14** | – |
| Average seconds per answer (T4) | 6.0 | **3.9** | – |

**Reading:** fine-tuning clearly changed the **form** of the answers. They are shorter, conversational, without lists or stage directions, and close to Elon's real length and filler rate. The **content** did not get closer: meaning similarity went down. The model sounds more like Elon but does not know his real positions better.

### LLM judge

A local `Qwen2.5-7B-Instruct` (4-bit) saw the question, Elon's real answer and the two model answers, and picked the one that sounds more like Elon and is closer in content. Every question was judged **twice with the order swapped**. A model wins only if both orders agree; otherwise it is a tie.

| Winner | Questions | Share |
|---|---|---|
| Base | 87 | 67.4% |
| Tie (orders disagreed) | 38 | 29.5% |
| Fine-tuned | 4 | 3.1% |

The judge prefers the longer, more polished and more "informative" base answers. This conflicts with the style measures above and is a known bias of LLM judges toward length and assistant-style writing. We therefore also prepared a blind human check: `human_check_sheet.csv` holds 20 random questions with the answers shuffled, and `human_check_key.csv` holds the key. Votes are added by uploading `human_check_votes.csv` and re-running the notebook. No votes have been added yet, so there is no human result to report.

### Failure cases

Picked from 88 automatically flagged candidates (answers that loop, lost to the base model in the judge, or are among the 10 lowest meaning similarities):

| id | Category | What went wrong |
|---|---|---|
| 1146 | off-topic | Asked about Twitter; talks about Tesla revenue from energy products (invented). |
| 1135 | too generic | "Things people think are impossible actually do happen…" — fits any question. |
| 1070 | made-up fact | Asked about the Model Y wiring harness; invents a Roadster frame history. |
| 1125 | made-up fact | Says "we're not going to be a rocket company… we will try to do better than SpaceX." |
| 1166 | harmful invented opinion | Invents a political grievance about Twitter censorship as the reason for buying it. |
| 1134 | cut off | Long list of robot tasks that stops mid-sentence at the token limit. |

**Outputs:** `base_vs_finetuned_answers.json`, `base_vs_finetuned_scores.csv`, `automatic_summary.csv`, `judge_results.csv`, `side_by_side.csv`, `failure_candidates.csv`, `human_check_sheet.csv`, `human_check_key.csv`.

---

## Part 5 – Quantization and Hugging Face

**Notebook:** `notebook.ipynb`, Part 3 (sections 15–28). It takes the `elon_lora` adapter from Part 3 and checks its SHA-256 (it matches `lora_B_rank32_lr2e-4`).

### Pipeline

1. Merge the rank-32 LoRA adapter into `Llama-3.2-3B-Instruct` in FP16.
2. Convert the merged model to GGUF F16 with llama.cpp, pinned to commit `7258196b`.
3. Quantize to **Q4_K_M** with `llama-quantize`.
4. Serve the GGUF with `llama-server` on CPU and answer all 129 test questions with the same prompt and settings (`temperature 0`, 256 tokens, `repeat_penalty 1.15`, `repeat_last_n 4096`).
5. Compare with the merged FP16 model, write a model card, and upload everything to Hugging Face.

**Steps 1–3 are not in the notebook.** They were done in an earlier Kaggle run. `notebook.ipynb` loads that run's FP16 predictions and Q4_K_M file from `OLD_RUN_DIR` (section 19) and runs only steps 4–5. To re-run it, attach that run's output as a notebook input, or change `OLD_RUN_DIR`.

### FP16 vs Q4_K_M (129 test questions)

| Measure | Merged FP16 | Q4_K_M GGUF |
|---|---|---|
| File size | 5.99 GB (as F16 GGUF) | **1.88 GB** (−68.6%) |
| Word-overlap F1 | 0.238 | 0.247 |
| Repeated 3-gram ratio | 0.0148 | 0.0158 |
| Mean answer length | 95.3 words | 94.3 words |

Quality stays essentially the same after 4-bit quantization while the file shrinks by about two thirds.

**Speed.** FP16 ran in Transformers on the T4 GPU in the earlier run (27.0 tok/s, 4.4 s per answer), and Q4_K_M ran in llama.cpp on the Kaggle CPU in this notebook (6.5 tok/s, 17.9 s per answer, ~6.7 GB RSS). Those runs used different hardware and are not a speed comparison. The fair comparison in `report.pdf` used both GGUFs on the same T4 and 20 questions: Q4_K_M was **1.99× faster** (66.9 vs 33.7 tok/s) and used **61% less GPU memory** (2.66 vs 6.78 GB).

### Published files

[adhamgom3a/Llama-3.2-3B-Talk-Like-Elon-GGUF](https://huggingface.co/adhamgom3a/Llama-3.2-3B-Talk-Like-Elon-GGUF): `talk-like-elon-Q4_K_M.gguf`, `README.md` (model card), `report5_comparison.csv`, `report5_results.json`, `fp16_test_predictions.csv`, `q4_k_m_test_predictions.csv`, `side_by_side_answers.csv`.

The repository name starts with "Llama" because Meta's Llama 3.2 licence requires it for derived models.

---

## Part 6 – FastAPI service

**Code:** `app/main.py`, `app/config.py`.

- At startup the service downloads `talk-like-elon-Q4_K_M.gguf` from Hugging Face (`hf_hub_download`) and loads it **once** with `llama-cpp-python` on **CPU only** (`n_gpu_layers=0`, all CPU threads, context 4096).
- Each `/chat` request is independent; no conversation history is kept. A lock serialises inference, because the llama.cpp model holds shared state.
- Each request uses the project system prompt and `repeat_penalty = 1.15`.
- Requests are validated with Pydantic; invalid bodies return **422**.
- The UI in `ui/` is mounted at `/ui/`, and `/` redirects there. Swagger docs are at `/docs`.

### Endpoints

**`GET /health`**

```json
{
  "status": "ok",
  "model": "adhamgom3a/Llama-3.2-3B-Talk-Like-Elon-GGUF",
  "base_model": "unsloth/Llama-3.2-3B-Instruct",
  "quantization": "Q4_K_M"
}
```

**`POST /chat`**

| Field | Type | Default | Allowed |
|---|---|---|---|
| `question` | string | required | 1–2,000 characters, not only whitespace |
| `max_new_tokens` | int | 256 | 1–512 |
| `temperature` | float | 0.7 | 0.0–1.5 |
| `seed` | int | 42 | any integer |

Response:

```json
{ "answer": "…", "latency_ms": 12345 }
```

Errors: `422` invalid body · `503` model not loaded yet · `500` inference failed or empty answer.

### Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `HF_REPO_ID` | `adhamgom3a/Llama-3.2-3B-Talk-Like-Elon-GGUF` | Hugging Face repo to download from |
| `GGUF_FILENAME` | `talk-like-elon-Q4_K_M.gguf` | GGUF file in that repo |
| `CORS_ALLOW_ORIGINS` | `*` | comma-separated allowed origins (credentials are off) |

CPU inference is slow. Expect several seconds to tens of seconds per answer, depending on `max_new_tokens` and the Codespace machine size.

---

## Part 7 – Web UI

**Code:** `ui/` — plain HTML, CSS and JavaScript, no build step.

- **API URL box** with a **Check API** button that calls `/health`. Leave the box empty when FastAPI serves the page at `/ui/`; otherwise enter the Codespaces URL (`https://<codespace>-8000.app.github.dev`). The value is saved in `localStorage`. The default is set in `ui/config.js`.
- **Question box** (max 2,000 characters, with a counter; Ctrl/⌘ + Enter to send).
- Controls for **max_new_tokens** (1–512), **temperature** (0–1.5) and an optional **seed**.
- **History** of questions and answers, newest first, with the **latency** of each answer and the settings used.
- Clear error messages for timeouts (180 s), network/CORS problems, 422, 404 and 5xx.
- Model output is inserted with `textContent` only, so it can never inject HTML.
- A visible note says that answers are AI-generated and are not real quotes.

**Running the UI on its own** (the API must allow CORS):

```bash
cd ui && python -m http.server 5500
```

---

## Team

| Role | Responsibility | Member |
|---|---|---|
| 1. Data collection | Collect, clean and store interview transcripts | Habiba Ali |
| 2. Q&A dataset | Build Q&A pairs and the train / val / test split | Shahad Fawzy |
| 3. Fine-tuning | Compare base models, train LoRA variants | Mesk Khaled |
| 4. Evaluation | Base vs fine-tuned evaluation, judge, failure analysis | Basmala Moataz |
| 5. Quantization / HF | Q4_K_M export, FP16 vs Q4 comparison, Hugging Face upload | Adham Gomaa |
| 6. FastAPI backend | API, model loading, validation, CPU inference, Codespaces | Moaaz Mohamed |
| 7. UI / report / integration | Web UI, final report, repository integration | Nada Saad |

The full technical report is in [`report.pdf`](report.pdf).

---

## Limitations and ethics

- **It impersonates a real, living person.** The model can invent statements, plans, opinions and personal experiences, and a fluent answer can be mistaken for a real quote. Never present its output as something Elon Musk said.
- **Style, not knowledge.** Fine-tuning made the answers sound like him (length, fillers, no lists) but did not make their content closer to his real answers (Part 4).
- **Limited, noisy data.** 930 training pairs from English interviews, 2013–2023, with some speaker mix-ups and comment-style "questions". The model knows nothing after 2023.
- **Simple metrics.** Word overlap, embedding similarity and repetition ratios do not measure factual accuracy or safety. The LLM judge has its own biases.
- **Safeguards in place:** an AI-generated warning in the UI, no conversation memory, a 512-token output cap and a repetition penalty. None of these checks facts.
- Do not use the model for current events, financial decisions or claims about real people without checking the original sources.

Built with Llama. The base model is licensed under the Llama 3.2 Community License.
