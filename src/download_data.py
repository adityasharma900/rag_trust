"""Fetch HotpotQA dev (distractor setting) and draw a seeded sample.

Tries three sources in order:
  1. HuggingFace parquet mirror (primary — reliable, needs pandas+pyarrow)
  2. `datasets` library, if installed (pip install datasets)
  3. Original CMU JSON mirror (often down)

Output: data/sample.json — list of items:
  {id, question, answer, gold: [[title, text], ...], distractors: [[title, text], ...]}
Gold paragraphs are those named in supporting_facts; the rest are distractors.
"""
import io
import json
import random
from pathlib import Path

import requests
import yaml

HF_PARQUET = ("https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/"
              "parquet/distractor/validation/0.parquet")
CMU_JSON = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def paragraph_text(sentences) -> str:
    return " ".join(str(s).strip() for s in sentences).strip()


def normalize_item(qid, question, answer, titles, sentences_per_title, gold_titles) -> dict:
    gold, distractors = [], []
    for title, sents in zip(titles, sentences_per_title):
        pair = [str(title), paragraph_text(sents)]
        (gold if str(title) in gold_titles else distractors).append(pair)
    return {"id": str(qid), "question": str(question), "answer": str(answer),
            "gold": gold, "distractors": distractors}


def fetch_hf_parquet() -> list[dict]:
    """Primary: HuggingFace auto-converted parquet (single validation shard)."""
    import pandas as pd  # pyarrow required for read_parquet
    print(f"downloading {HF_PARQUET} ...")
    r = requests.get(HF_PARQUET, timeout=(15, 600))
    r.raise_for_status()
    df = pd.read_parquet(io.BytesIO(r.content))
    items = []
    for _, row in df.iterrows():
        ctx, sf = row["context"], row["supporting_facts"]
        items.append(normalize_item(row["id"], row["question"], row["answer"],
                                    list(ctx["title"]), list(ctx["sentences"]),
                                    {str(t) for t in sf["title"]}))
    return items


def fetch_datasets_lib() -> list[dict]:
    """Fallback: HuggingFace `datasets` library (pip install datasets)."""
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    items = []
    for row in ds:
        ctx, sf = row["context"], row["supporting_facts"]
        items.append(normalize_item(row["id"], row["question"], row["answer"],
                                    ctx["title"], ctx["sentences"], set(sf["title"])))
    return items


def fetch_cmu_json() -> list[dict]:
    """Last resort: original CMU mirror (frequently down/firewalled)."""
    print(f"downloading {CMU_JSON} ...")
    r = requests.get(CMU_JSON, timeout=(15, 600))
    r.raise_for_status()
    items = []
    for item in r.json():
        gold_titles = {t for t, _ in item["supporting_facts"]}
        items.append(normalize_item(item["_id"], item["question"], item["answer"],
                                    [t for t, _ in item["context"]],
                                    [s for _, s in item["context"]], gold_titles))
    return items


def fetch_any() -> list[dict]:
    errors = []
    for name, fn in [("huggingface-parquet", fetch_hf_parquet),
                     ("datasets-library", fetch_datasets_lib),
                     ("cmu-json", fetch_cmu_json)]:
        try:
            items = fn()
            print(f"loaded {len(items)} items via {name}")
            return items
        except Exception as e:  # noqa: BLE001 — try next source
            errors.append(f"  {name}: {type(e).__name__}: {e}")
            print(f"source failed: {name} ({type(e).__name__})")
    raise SystemExit("All sources failed:\n" + "\n".join(errors) +
                     "\nManual option: place hotpot_dev_distractor_v1.json at "
                     f"{ROOT / CFG['paths']['raw_dataset']} and use fetch_cmu_json-style format.")


def build_sample(items: list[dict], out_path: Path, n: int, seed: int) -> None:
    rng = random.Random(seed)
    rng.shuffle(items)
    sample = []
    for it in items:
        # keep only items with exactly 2 gold paragraphs and a short factoid answer
        if len(it["gold"]) == 2 and it["answer"] and len(it["answer"]) < 60:
            sample.append(it)
        if len(sample) >= n:
            break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sample, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(sample)} questions -> {out_path}")


if __name__ == "__main__":
    items = fetch_any()
    build_sample(items, ROOT / CFG["paths"]["sample"], CFG["n_questions"], CFG["seed"])
