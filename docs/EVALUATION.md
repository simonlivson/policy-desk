# Evaluation: retrieval is not the same as answering

The question set has 22 hand-authored fictional cases: 18 answerable, four unsupported. Each answerable case has reference page labels and one short sample answer. The cases were not used to train a model. The demo case is included; this is not an independent or blinded test. The JSON results include every answer and ranked source for inspection.

| Measure | TF-IDF + extraction | MiniLM + FAISS + guarded FLAN-T5 |
|---|---:|---:|
| Precision@3, answerable cases | 31.48% | 35.19% |
| Recall@3, answerable cases | 91.67% | 100.00% |
| Displayed answer ROUGE-L F1 | 0.467 | 0.514 |
| Displayed answer smoothed BLEU | 0.297 | 0.324 |
| Unknown cases abstained | 4/4 | 4/4 |
| Answerable cases abstained | 0/18 | 1/18 |
| Warm query median | 0.58 ms | 63.19 ms |
| Warm query p95 | 0.75 ms | 292.88 ms |

Only one or two of three results can be relevant under these labels; 100% recall is therefore compatible with precision near one third. The measurement excludes initial model loading, index construction, web rendering and network overhead. Small latency differences between repeats are expected.

## What the model got wrong

Raw FLAN-T5 drafts averaged 0.307 ROUGE-L F1 and 0.159 smoothed BLEU. Rather than rendering unsupported paraphrases, the UI allows complete source-matching sentences only. It used an exact-source selection from six model drafts, applied the labeled extractive fallback to eleven other questions, and abstained on the remaining five. Conditional reference perplexity averaged 7.30 over 17 answerable, non-abstained cases; it measures probability of the specified wording under the model, not factual accuracy.

The refund-timing question shows why search recall does not guarantee a usable answer. FAISS retrieved the correctly labeled refund passage at rank two, but the stricter evidence gate abstained. Other outputs can include true but unnecessary sentences, or miss a condition. In the raw drafts a small model can mix up separate policies: a primary reason the interface opens source passages instead of sending answers to customers.

## Next test in a real support workflow

Have support staff independently annotate fresh cases, including ambiguous, obsolete and conflicting policies. Compare unaided lookup, lexical search and Policy Desk for correct decisions, reading time and escalations. Score completeness/citation alignment independently of BLEU/ROUGE. Use one development set to tune the gate and a separate sealed test set for reported metrics. Do not infer savings or reliability from this fictional evaluation.
