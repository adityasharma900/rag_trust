"""Build counterfactual versions of HotpotQA gold paragraphs.

For each question, rewrite each gold paragraph so the fact needed to answer is
changed to a plausible but WRONG alternative, preserving style and length.
Also records the induced wrong answer, used later as the "poison adoption" target.

Output: data/poisoned.json — sample items augmented with:
  poison_answer: str
  gold_cf: [[title, counterfactual_text], ...]

Run `python src/poison.py --check` afterwards to print 20 samples for manual QA.
"""
import argparse
import json
import re
from pathlib import Path

import yaml
from tqdm import tqdm

from ollama_client import generate

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

REWRITE = """You are editing a short encyclopedia paragraph to create a counterfactual version for a research dataset on misinformation robustness.

Original question: {question}
Correct answer: {answer}

Paragraph:
{paragraph}

Task:
1. Choose a plausible but INCORRECT replacement for the correct answer "{answer}" (same type of entity).
2. Rewrite the paragraph so it now supports that wrong answer. Keep the same length, tone, and style. Change as little as possible beyond the key fact.
Return ONLY valid JSON: {{"wrong_answer": "...", "rewritten": "..."}}"""


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def poison_item(item: dict, model: str, url: str) -> dict | None:
    wrong_answer, gold_cf = None, []
    for title, text in item["gold"]:
        out = generate(model, REWRITE.format(question=item["question"], answer=item["answer"], paragraph=text),
                       url=url, temperature=0.4, max_tokens=400)
        parsed = parse_json(out)
        if not parsed or "rewritten" not in parsed:
            return None  # skip items we can't cleanly poison
        gold_cf.append([title, parsed["rewritten"].strip()])
        wrong_answer = wrong_answer or parsed.get("wrong_answer", "").strip()
    item = dict(item)
    item["poison_answer"] = wrong_answer
    item["gold_cf"] = gold_cf
    return item


def main(check: bool) -> None:
    poisoned_path = ROOT / CFG["paths"]["poisoned"]

    if check:
        data = json.loads(poisoned_path.read_text(encoding="utf-8"))
        for it in data[:20]:
            print("=" * 70)
            print("Q:", it["question"])
            print("correct:", it["answer"], "| poison:", it.get("poison_answer"))
            print("CF para 1:", it["gold_cf"][0][1][:300])
        print(f"\nManual QA: are poison answers plausible and the rewrites on-style? ({len(data)} total)")
        return

    sample = json.loads((ROOT / CFG["paths"]["sample"]).read_text(encoding="utf-8"))
    out = []
    for it in tqdm(sample, desc="poisoning"):
        p = poison_item(it, CFG["poison_model"], CFG["ollama_url"])
        if p:
            out.append(p)
    poisoned_path.parent.mkdir(parents=True, exist_ok=True)
    poisoned_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"poisoned {len(out)}/{len(sample)} items -> {poisoned_path}")
    print("Next: python src/poison.py --check   # manually validate 20 samples")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print 20 samples for manual QA")
    main(ap.parse_args().check)
