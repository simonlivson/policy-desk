"""Run from repo root: python -m eval.run --mode offline --out eval/offline-results.json."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import tempfile

from policy_desk.engine import make_desk, words


def label(p):
    return f"{p.document}:{p.page}"


def overlap_measures(answer, reference):
    """ROUGE-L F1 and add-one-smoothed sentence BLEU-4, defined here for reproducibility."""
    candidate, target = words(answer), words(reference)
    if not candidate or not target:
        return 0., 0.
    previous = [0] * (len(target) + 1)
    for word in candidate:
        row = [0]
        for j, other in enumerate(target, 1):
            row.append(previous[j-1] + 1 if word == other else max(previous[j], row[-1]))
        previous = row
    rouge_l = 2 * previous[-1] / (len(candidate) + len(target))
    ratios = []
    for n in range(1, min(4, len(candidate)) + 1):
        counts = Counter(tuple(candidate[i:i+n]) for i in range(len(candidate)-n+1))
        gold = Counter(tuple(target[i:i+n]) for i in range(len(target)-n+1))
        clipped = sum((counts & gold).values())
        ratios.append(math.log((clipped+1) / (sum(counts.values())+1)))
    bleu = math.exp(min(0, 1-len(target)/len(candidate)) + statistics.mean(ratios))
    return rouge_l, bleu


def mean(values):
    return round(statistics.mean(values), 5) if values else None


def run(mode, k):
    path = Path(__file__).resolve().with_name("cases.json")
    rows = json.loads(path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as directory:
        desk = make_desk(Path(directory) / "eval.sqlite3", mode)
        # Warm both the index and the generation engine before timing questions.
        desk.rank(rows[0]["question"], k)
        if mode == "ml":
            desk.generate("Summarize the damaged parcel policy.", [desk.rank(rows[0]["question"], k)[0][0]])
        observations, measures = [], {x: {"precision": [], "recall": []} for x in (
            ["tfidf", "faiss"] if mode == "ml" else ["tfidf"])}
        rouge, bleu, times, pp, draft_rouge, draft_bleu = [], [], [], [], [], []
        pp_available = False
        if mode == "ml":
            from policy_desk import cpu_models
            pp_available = hasattr(cpu_models, "reference_perplexity")
        for row in rows:
            question = row["question"]
            truth = set(row["relevant"])
            ranks = {x: desk.rank(question, k, x) for x in measures}
            top = {x: [label(p) for p,_ in ranked] for x,ranked in ranks.items()}
            result = desk.query(question, k)
            times.append(result["latency_ms"])
            if truth:
                for x, ranked in top.items():
                    hit = len(set(ranked) & truth)
                    measures[x]["precision"].append(hit / k)
                    measures[x]["recall"].append(hit / len(truth))
                rl, bl = overlap_measures("" if result["abstained"] else result["answer"], row["reference"])
                rouge.append(rl)
                bleu.append(bl)
                if mode == "ml":
                    dr, db = overlap_measures(result["generation_draft"] or "", row["reference"])
                    draft_rouge.append(dr)
                    draft_bleu.append(db)
                if result["sources"] and pp_available:
                    used = {s["id"] for s in result["sources"] if s["used"]}
                    source_passages = [p for p,_ in ranks["faiss"] if p.id in used]
                    pp.append(cpu_models.reference_perplexity(desk.generation_input(question, source_passages),
                                                               row["reference"]))
            observations.append({"question": question, "expected_pages": sorted(truth),
                                 "ranked_pages": top, "answer": result["answer"],
                                 "latency_ms": result["latency_ms"], "abstained": result["abstained"],
                                 "synthesis": result["synthesis"], "generation_draft": result["generation_draft"]})
        answerable = [row for row in observations if row["expected_pages"]]
        unknown = [row for row in observations if not row["expected_pages"]]
        return {
            "mode":mode, "questions":len(rows), "answerable":len(answerable), "unanswerable":len(unknown), "k":k,
            "retrieval": {key: {f"precision_at_{k}":mean(val["precision"]),
                                f"recall_at_{k}":mean(val["recall"])} for key,val in measures.items()},
            "rouge_l_f1": mean(rouge), "smoothed_sentence_bleu": mean(bleu),
            "raw_generation_rouge_l_f1": mean(draft_rouge),
            "raw_generation_smoothed_sentence_bleu": mean(draft_bleu),
            "synthesis_counts":dict(Counter(x["synthesis"] for x in observations)),
            "conditional_reference_perplexity_mean": mean(pp), "perplexity_count": len(pp),
            "abstained_unanswerable": sum(x["abstained"] for x in unknown),
            "abstained_answerable": sum(x["abstained"] for x in answerable),
            "warm_query_median_ms": round(statistics.median(times),2),
            "warm_query_p95_ms": sorted(times)[math.ceil(.95*len(times))-1],
            "notes":"Answerable-only retrieval and overlap metrics; answer abstentions scored 0 on overlap. Toy fictional corpus, author-written labels, not independent human review.",
            "observations": observations,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline","ml"], default="offline")
    parser.add_argument("--k", type=int, choices=range(1,6), default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report=json.dumps(run(args.mode,args.k), indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report)
