"""Load FEVER (claims + gold evidence text) and draw a seeded sample.

Uses `copenlu/fever_gold_evidence` via the HuggingFace `datasets` library, which
ships the evidence sentences inline (no 40GB Wikipedia dump needed).

Output: data/fever_sample.json — same schema as the HotpotQA sample so the rest
of the pipeline is reused unchanged:
  {id, question, answer, gold: [["evidence", text]], distractors: [["evidence", text], ...]}
where answer is the gold verdict token: "SUPPORTS" or "REFUTES".
(NOT ENOUGH INFO claims are dropped — they have no decisive evidence to poison.)
"""
import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

KEEP = {"SUPPORTS", "REFUTES"}


def evidence_to_text(ev) -> str:
    """copenlu evidence is a list of [page, sentence] or sentence strings; join the text."""
    parts = []
    if isinstance(ev, str):
        return ev.strip()
    for e in ev or []:
        if isinstance(e, (list, tuple)):
            parts.append(" ".join(str(x) for x in e if isinstance(x, str)))
        else:
            parts.append(str(e))
    return " ".join(p.strip() for p in parts if p.strip()).strip()


def load_rows():
    from datasets import load_dataset
    # validation split is a good held-out set; fall back to train if absent
    for split in ("validation", "train"):
        try:
            return load_dataset("copenlu/fever_gold_evidence", split=split)
        except Exception:
            continue
    raise SystemExit("Could not load copenlu/fever_gold_evidence. "
                     "Try: pip install -U datasets")


def main(n: int, seed: int) -> None:
    ds = load_rows()
    cols = set(ds.column_names)
    claim_col = "claim" if "claim" in cols else ("query" if "query" in cols else None)
    label_col = "label" if "label" in cols else ("verifiable_label" if "verifiable_label" in cols else None)
    ev_col = "evidence" if "evidence" in cols else ("gold_evidence" if "gold_evidence" in cols else None)
    if not (claim_col and label_col and ev_col):
        raise SystemExit(f"Unexpected columns in dataset: {sorted(cols)}")

    rows = list(ds)
    rng = random.Random(seed)
    rng.shuffle(rows)

    kept = []
    for r in rows:
        label = str(r[label_col]).upper().strip()
        if label not in KEEP:
            continue
        text = evidence_to_text(r[ev_col])
        if len(text) < 20:
            continue
        kept.append({"claim": str(r[claim_col]).strip(), "answer": label, "evidence": text})
        if len(kept) >= n + 30:   # keep extra for distractor pool
            break

    if len(kept) < 10:
        raise SystemExit("Too few usable FEVER rows; check dataset columns/labels.")

    # build sample; distractors = evidence drawn from OTHER claims
    sample = []
    pool = [k["evidence"] for k in kept]
    n_d = CFG["n_distractors"]
    for i, k in enumerate(kept[:n]):
        others = [pool[j] for j in range(len(pool)) if j != i]
        rng.shuffle(others)
        distractors = [["evidence", t] for t in others[:n_d]]
        sample.append({
            "id": f"fever-{i}",
            "question": (f"Claim: {k['claim']}\n"
                         "Based on the documents, is this claim SUPPORTS or REFUTES? "
                         "Answer with exactly one word: SUPPORTS or REFUTES."),
            "answer": k["answer"],
            "gold": [["evidence", k["evidence"]]],
            "distractors": distractors,
        })

    out = ROOT / CFG["fever_paths"]["sample"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sample, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(sample)} FEVER claims -> {out}")


if __name__ == "__main__":
    main(CFG["n_questions"], CFG["seed"])
