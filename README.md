# Policy Desk
### Find the right support policy before telling a customer what to do

Policy Desk is my second hackathon project: a CPU-only **document search and summarization** app for the fictional retailer Harbor & Pine. A support rep can ask a natural-language question about a damaged parcel, a return, a refund or another policy, check the original passage, and make the final decision. If the library doesn't provide enough evidence, the app asks for human review.

My [first hackathon](https://github.com/simonlivson/crypto-market-explorer) used a notebook and a Streamlit dashboard to tell a story about historical crypto data. Here I reused the idea of making conclusions traceable, but changed the engineering problem: unstructured text, retrieval, a model-backed API, and an evaluation with known answers.

## What it does

- Starts with five fictional policy files (17 short sections), and accepts small text-based PDFs, Word DOCX and UTF-8 TXT files.
- Cites the PDF page or logical DOCX/TXT section. DOCX section numbers are not physical Word page numbers.
- Creates MiniLM embeddings on CPU and searches an exact FAISS index.
- Generates a draft with FLAN-T5 Small, then displays only complete sentences that occur in the selected evidence. If no draft sentence matches, the system labels and uses direct extraction from qualifying sources, or abstains if that fails. Sources are always available for review on supported answers.
- Compares retrieval against a character n-gram TF-IDF baseline; evaluates search and summary separately.
- Provides both a Streamlit UI and a lightweight browser UI on the FastAPI server, plus a read-only optional MCP integration.

## Run on another computer

Use **Python 3.12**, a terminal, and a virtual environment. Extract the project ZIP and run the commands from the folder containing this README. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m policy_desk.download_models
$env:POLICY_DESK_MODE = "ml"
.\.venv\Scripts\python.exe -m uvicorn policy_desk.api:app_factory --factory --port 8000
```

On macOS/Linux use `python3.12 -m venv .venv`, `source .venv/bin/activate`, the same `python -m pip ...` and `python -m policy_desk.download_models` commands, then:

```bash
POLICY_DESK_MODE=ml python -m uvicorn policy_desk.api:app_factory --factory --port 8000
```

Open <http://localhost:8000> for the browser app or <http://localhost:8000/docs> for API docs. For Streamlit, keep that terminal running, open a second one, and change to the project folder (the folder with this README) before running:

```bash
python -m streamlit run policy_desk/ui.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

On Windows run `.\.venv\Scripts\python.exe -m streamlit run policy_desk/ui.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false`. The Streamlit client runs at <http://localhost:8501>. No API key or GPU is needed. The one-time HTTPS download is about 116 MiB and verifies pinned SHA-256 checksums. First query loads the models; later requests reuse them. Run without the mode variable (or set `POLICY_DESK_MODE=offline`) for TF-IDF plus extraction, with no model downloads. Offline output is **not** Transformer generation. To re-index demo files from an older version, set `POLICY_DB` to a new path and upload them again. This leaves the original SQLite database untouched.

```bash
docker compose up --build
```

This recipe builds and downloads the model at build time, binds the browser/API to localhost:8000 and Streamlit to localhost:8501, and stores the SQLite database in a named volume. It is also structured for a Docker host via its configurable `PORT`. The native Windows test is distinct from this container recipe; Docker and cloud deployment have not been verified. Keep the default demo local; authorize and secure any hosting separately.

## Try it

1. Ask: **My parcel arrived damaged. How soon should I report it, and what proof do I need?** Open the used source, **support.txt, page 1**. It says to report within **7 calendar days**, include your order number and photos of the damaged item, packaging and shipping label, and keep the packaging while the case is reviewed.
2. Ask: **Do you offer a student discount?** The seed library has no student-discount policy, so the demo should abstain.
3. Optional: upload a fictional PDF, DOCX or TXT, ask about its new policy, then reopen the running app with the same SQLite file to show persistence.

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

```bash
python -m eval.run --mode offline --out eval/offline-results.json
python -m eval.run --mode ml --out eval/ml-results.json
python -m unittest discover -s tests -v
```

A Streamlit client integration check is also available: `python -X utf8 -m tests.check_ui`. Set `POLICY_DESK_MODE=ml` to exercise it with the downloaded models.

To enable the model integration test, set `POLICY_TEST_ML=1` in your shell after downloading models. The 22 author-labeled questions contain 18 answerable and 4 unanswerable cases. This is a small fictional test set, not a guarantee of performance on real support conversations, and labels were not independently validated. It does not use customer data or a fine-tuning dataset.

Read [evaluation notes](docs/EVALUATION.md) and both JSON reports for per-case scores and answers. Retrieval precision asks how many of the top three passages were labeled relevant; recall asks how many labeled passages were retrieved. Summary ROUGE-L and smoothed BLEU measure word overlap, not truth. Conditional perplexity compares reference token probabilities in FLAN-T5 and has no offline equivalent. All latency uses warm CPU runs; download and model initialization are excluded.

## Limits and business value

The decision is whether a support rep has enough policy evidence to act, not whether a chatbot can sound certain. The intended value is faster lookup and more consistent handling, not a measured dollar saving. In a real pilot, compare median lookup time and rate of correct policy decisions with and without the app on unseen, human-reviewed support cases.

The sources can still be outdated, contradictory, or irrelevant. A copied sentence is not proof it answers the question or covers every condition. PDF extraction excludes OCR, and automatic folder watching is not implemented. This is a single shared local demo library, not a multi-tenant service. A public or work-data version needs authentication, per-user access, upload isolation, deletion and retention, and verified hosting and privacy controls.

## Find your way around Policy Desk

- `corpus/`: fictional Harbor & Pine policies.
- `policy_desk/`: application, retrieval, API and model code.
- `eval/`: fictional evaluation questions, runner and reports.
- `docs/EVALUATION.md`: evaluation results and limitations.
- `tests/`: application and optional model and browser checks.

Use the setup steps above to run offline (TF-IDF and extraction) or in ML mode (MiniLM, FAISS and guarded FLAN-T5). For a quick reviewer check, ask how to report a damaged parcel, open the cited passage and verify the seven-calendar-day deadline and evidence requirements. Then ask about a student discount and check that the app abstains. The fictional evaluation measures retrieval and answers separately; it does not establish real support performance.
