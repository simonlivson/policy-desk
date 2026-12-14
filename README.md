# Policy Desk: Find and Verify the Right Support Policy

**DI Hackathon 2 · CPU-only document search and summarization**

## Screenshots

**Damaged parcel (earlier build):** The answer shows its cited passage from `support.txt`, page 1, so a rep can check the seven-calendar-day deadline and evidence list.

![Policy Desk browser demo showing the damaged-parcel answer and its original cited passage](docs/policy-desk-demo.png)

*Browser screenshot from an earlier demo build. Current uploads also accept DOCX, and the answer path and timing shown here are not the current benchmark.*

## Short Description

Policy Desk is a local demo for the fictional retailer Harbor & Pine. A support rep can ask a question about a damaged parcel, return or refund, inspect the cited policy, and decide what to do. If the documents do not support an answer, the app flags it for human review instead of guessing.

## Results at a glance

Both modes searched the same five fictional TXT policies across 22 questions. Retrieval recall is measured against labeled sources on the 18 answerable cases. It is not answer accuracy.

| Measure | TF-IDF + extraction | MiniLM + FAISS + guarded FLAN-T5 |
| --- | ---: | ---: |
| Top-three retrieval recall (search only) | 91.67% | 100.00% |
| Unsupported questions declined | 4/4 | 4/4 |
| Answerable questions declined | 0/18 | 1/18 |

The ML search found the relevant refund passage at rank two, but the answer gate still declined that question. All 17 displayed ML answers used direct extraction in this run. See the [full evaluation](docs/EVALUATION.md) for answer scores, CPU timings and limits. PDF and DOCX handling were tested separately.

## Problem Statement

Before advising a customer, a rep needs to know what the policy actually says and where it says it. The goal is to make that lookup faster and easier to check, not to automate the rep’s decision.

My [first hackathon](https://github.com/simonlivson/crypto-market-explorer) made findings traceable in a notebook and dashboard. Here, I applied that same idea to unstructured policy documents: find the relevant text, show its source, and measure search separately from answering.

## Try it

1. Ask: **My parcel arrived damaged. How soon should I report it, and what proof do I need?** Open the used source, **support.txt, page 1**. It says to report within **7 calendar days**, include your order number and photos of the damaged item, packaging and shipping label, and keep the packaging while the case is reviewed.
2. Ask: **Do you offer a student discount?** The seed library has no student-discount policy, so the demo should abstain.
3. Optional: upload a fictional PDF, DOCX or TXT, ask about its new policy, then reopen the running app with the same SQLite file to show persistence.

## Data Sources

Five fictional Harbor & Pine TXT policies and 22 author-labeled questions. No customer data is included. Uploaded DOCX and text-based PDF files are supported but are not part of the retrieval benchmark.

## Tech Stack

Python 3.12, SQLite, pypdf, python-docx, tokenizers, scikit-learn, MiniLM, FAISS, FLAN-T5 Small, ONNX Runtime, FastAPI and Streamlit. The browser client is plain HTML and JavaScript.

## Project Structure

| Path | Purpose |
| --- | --- |
| [`corpus/`](corpus/) | Five fictional Harbor & Pine policy documents |
| [`policy_desk/`](policy_desk/) | File ingestion, retrieval, model code, API and both user interfaces |
| [`eval/`](eval/) | Fictional questions, evaluation runner and saved results |
| [`docs/`](docs/) | Evaluation write-up and optional MCP setup |
| [`tests/`](tests/) | App, model and interface checks |

## How to Run the Project

Use **Python 3.12**, a terminal, and a virtual environment. Either download and extract the GitHub ZIP or clone the repository:

```bash
git clone https://github.com/simonlivson/policy-desk.git
cd policy-desk
```

Run the commands from the folder containing this README.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m policy_desk.download_models
$env:POLICY_DESK_MODE = "ml"
.\.venv\Scripts\python.exe -m uvicorn policy_desk.api:app_factory --factory --port 8000
```

### macOS or Linux

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m policy_desk.download_models
POLICY_DESK_MODE=ml ./.venv/bin/python -m uvicorn policy_desk.api:app_factory --factory --port 8000
```

### Open the app

Open <http://localhost:8000> for the browser app or <http://localhost:8000/docs> for API docs. To use Streamlit, leave the API running and open a second terminal in the project folder. On macOS or Linux:

```bash
./.venv/bin/python -m streamlit run policy_desk/ui.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

On Windows run `.\.venv\Scripts\python.exe -m streamlit run policy_desk/ui.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false`. Open <http://localhost:8501> for Streamlit. Both addresses are local to the computer running the app; they are not hosted demos. No API key or GPU is needed. The one-time HTTPS download is about 116 MiB and verifies pinned SHA-256 checksums. First query loads the models; later requests reuse them. For TF-IDF plus extraction, skip the model download and start the API in Offline mode: set `$env:POLICY_DESK_MODE = "offline"` in PowerShell, or prefix the macOS/Linux API command with `POLICY_DESK_MODE=offline` instead of `POLICY_DESK_MODE=ml`. Offline output is **not** Transformer generation. To re-index demo files from an older version, set `POLICY_DB` to a new path and upload them again. This leaves the original SQLite database untouched.

### Optional Docker recipe (not runtime-verified)

```bash
docker compose up --build
```

This recipe builds and downloads the model at build time, binds the browser/API to localhost:8000 and Streamlit to localhost:8501, and stores the SQLite database in a named volume. It is also structured for a Docker host via its configurable `PORT`. The native Windows test is distinct from this container recipe; Docker and cloud deployment have not been verified. Keep the default demo local; authorize and secure any hosting separately.

## Main features

- Starts with five fictional policy files (17 short sections), and accepts small text-based PDFs, Word DOCX and UTF-8 TXT files.
- Cites the PDF page or logical DOCX/TXT section. DOCX section numbers are not physical Word page numbers.
- Creates MiniLM embeddings on CPU and searches an exact FAISS index.
- Generates a draft with FLAN-T5 Small, then displays only complete sentences that occur in the selected evidence. If no draft sentence matches, the system labels and uses direct extraction from qualifying sources, or abstains if that fails. Sources are always available for review on supported answers.
- Compares retrieval against a character n-gram TF-IDF baseline; evaluates search and summary separately.
- Provides both a Streamlit UI and a lightweight browser UI on the FastAPI server, plus a read-only optional MCP integration.

## How the pieces fit

```text
PDF/DOCX/TXT → extract + clean → page/section chunks → SQLite document + passage rows
                                                         |
                                    MiniLM → normalized embeddings → FAISS exact index
                                                         |
Question → FastAPI → rank passages → evidence check → bounded top-k context → FLAN-T5 draft
                                                         |                 |
                                              no evidence: abstain    verbatim check / fallback
                                                                           |
                                                                     answer + passages
```

- **SQL vs FAISS:** SQLite stores source IDs, names and original passage text. FAISS stores vectors in memory for comparison; the API rebuilds the vector index when documents change or a process restarts.
- **Chunking:** Uses the pinned MiniLM WordPiece tokenizer. Target 224 tokens, hard cap 240 before special tokens, with about 40 tokens of overlap. Short sections stay intact. PDF cleanup strips repeated short edge lines conservatively across multiple pages.
- **Model and runtime:** the code uses two CPU threads per ONNX session, length-bounded generation, and pinned quantized model exports from Hugging Face: [MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) and [FLAN-T5](https://huggingface.co/Xenova/flan-t5-small).
- **MCP:** [run the optional local read-only MCP adapter](docs/MCP.md). This exposes existing search and library functions to an MCP client; a separate bounded model-routed CLI can choose one of two read-only MCP tools. The core app is not an autonomous agent.
- **Separate manual controls:** no LoRA, no supervised or unsupervised model training, no claim of production ML, and no automated customer reply. The app is a prototype with a trained model doing inference.

## CPU trade-offs and model choice

- **Why FLAN-T5 Small:** I chose a compact, instruction-tuned T5 model with pinned quantized ONNX exports so it could run locally on CPU. BART and vanilla T5 were alternatives in the brief, not measured comparisons in this demo.
- **Chunking and embeddings:** A medium window keeps nearby policy clauses together; overlap protects boundary text at the cost of repeating some tokens. The chunk ceiling leaves headroom below the MiniLM encoder's 256-token limit. Embeddings run in batches of up to four; the same packaged tokenizer makes ingestion consistent in both modes.
- **Exact index:** FAISS IndexFlatIP compares each normalized vector directly. It needs no IVF training or tuning, which is appropriate for 17 short sections. It also scans all stored vectors, so I would benchmark latency and memory before using it on a much larger corpus.
- **Generation is per question:** The API handles one query at a time per generation call; there is no queue to batch unrelated questions. Once the evidence gate passes, the default three ranked passages each get space in a 512-token FLAN prompt. Longer passages are excerpted rather than silently dropping the third. Output is capped at 56 tokens. Only complete sentences from the qualifying evidence can be displayed; the app falls back to direct extraction or abstains.
- **Latency:** Measure warm lookup and generation separately from model downloads and startup. See the [evaluation report](docs/EVALUATION.md) for the observed cost of the ML path and the fallback rate.

## Reproduce the evaluation

Run from the repository root. The examples save new evaluation reports to your temporary folder without overwriting the committed results. Download the models before running the ML evaluation or model integration tests.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\python.exe -m eval.run --mode offline --out "$env:TEMP\policy-desk-offline-results.json"
.\.venv\Scripts\python.exe -m eval.run --mode ml --out "$env:TEMP\policy-desk-ml-results.json"
$env:POLICY_TEST_ML = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
$env:POLICY_DESK_MODE = "ml"
.\.venv\Scripts\python.exe -X utf8 -m tests.check_ui
```

**macOS or Linux:**

```bash
./.venv/bin/python -m eval.run --mode offline --out "${TMPDIR:-/tmp}/policy-desk-offline-results.json"
./.venv/bin/python -m eval.run --mode ml --out "${TMPDIR:-/tmp}/policy-desk-ml-results.json"
POLICY_TEST_ML=1 ./.venv/bin/python -m unittest discover -s tests -v
POLICY_DESK_MODE=ml ./.venv/bin/python -X utf8 -m tests.check_ui
```

The 22 author-labeled questions contain 18 answerable and 4 unanswerable cases. This is a small fictional test set, not a guarantee of performance on real support conversations; labels were not independently validated. It does not use customer data or a fine-tuning dataset.

Read [evaluation notes](docs/EVALUATION.md) and both JSON reports for per-case scores and answers. Retrieval precision asks how many of the top three passages were labeled relevant; recall asks how many labeled passages were retrieved. Summary ROUGE-L and smoothed BLEU measure word overlap, not truth. Conditional perplexity compares reference token probabilities in FLAN-T5 and has no offline equivalent. All latency uses warm CPU runs; download and model initialization are excluded.

## Limits and business value

The decision is whether a support rep has enough policy evidence to act, not whether a chatbot can sound certain. The intended value is faster lookup and more consistent handling, not a measured dollar saving. In a real pilot, compare median lookup time and rate of correct policy decisions with and without the app on unseen, human-reviewed support cases.

The sources can still be outdated, contradictory, or irrelevant. A copied sentence is not proof it answers the question or covers every condition. PDF extraction excludes OCR, and automatic folder watching is not implemented. This is a single shared local demo library, not a multi-tenant service. A public or work-data version needs authentication, per-user access, upload isolation, deletion and retention, and verified hosting and privacy controls.
