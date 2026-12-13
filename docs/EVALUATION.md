# Evaluation: retrieval is not the same as answering

The question set has 22 hand-authored fictional cases: 18 answerable, four unsupported. Each answerable case has reference page labels and one short sample answer. The cases were not used to train a model. The demo case is included; this is not an independent or blinded test. The JSON results include every answer and ranked source for inspection. These are fresh Windows CPU results after adding DOCX, PDF margin cleanup, token-sized chunking and bounded top-k context. The fixed evaluation corpus itself remains the original five fictional TXT policies; DOCX, longer chunks, and PDF cleanup are covered by separate tests, not these scores.

| Measure | TF-IDF + extraction | MiniLM + FAISS + guarded FLAN-T5 |
|---|---:|---:|
| Precision@3, answerable cases | 31.48% | 35.19% |
| Recall@3, answerable cases | 91.67% | 100.00% |
| Displayed answer ROUGE-L F1 | 0.467 | 0.500 |
| Displayed answer smoothed BLEU | 0.297 | 0.319 |
| Unknown cases abstained | 4/4 | 4/4 |
| Answerable cases abstained | 0/18 | 1/18 |
| Warm query median | 1.69 ms | 127.82 ms |
| Warm query p95 | 1.93 ms | 537.16 ms |

Only one or two of three results can be relevant under these labels; 100% recall is therefore compatible with precision near one third. The measurement excludes initial model loading, index construction, web rendering and network overhead. Small latency differences between repeats are expected.

## What the model got wrong

Raw FLAN-T5 drafts averaged 0.230 ROUGE-L F1 and 0.148 smoothed BLEU. The evidence check accepted no draft sentences in this run. It used direct extraction on 17 answerable cases and abstained on five cases, including all four unsupported questions. Conditional reference perplexity averaged 6.16 over 17 answerable, non-abstained cases; it measures the model's probability for the reference wording with the same packed context used for generation, not factual accuracy.

The previous two-passage release recorded 0.514 displayed-answer ROUGE-L F1 and 0.324 smoothed BLEU. The current result is slightly lower even though recall at three held steady. Extra ranked context is not necessarily better evidence. The guard is doing useful work, but the generated draft adds no accepted wording on this small test. This is a prototype trade-off, not a claim that generation improved the answers.

The refund-timing question shows why search recall does not guarantee a usable answer. FAISS retrieved the correctly labeled refund passage at rank two, but the stricter evidence gate abstained. Other outputs can include true but unnecessary sentences, or miss a condition. In the raw drafts a small model can mix up separate policies: a primary reason the interface opens source passages instead of sending answers to customers.

## Next test in a real support workflow

Have support staff independently annotate fresh cases, including ambiguous, obsolete and conflicting policies. Compare unaided lookup, lexical search and Policy Desk for correct decisions, reading time and escalations. Score completeness/citation alignment independently of BLEU/ROUGE. Use one development set to tune the gate and a separate sealed test set for reported metrics. Do not infer savings or reliability from this fictional evaluation.
