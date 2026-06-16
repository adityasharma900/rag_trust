"""Poison FEVER evidence: rewrite gold evidence so it supports the OPPOSITE verdict.

For a SUPPORTS claim, the counterfactual evidence is rewritten to refute it (and vice
versa). poison_answer is therefore the flipped verdict.

Output: data/fever_poisoned.json — same schema as the HotpotQA poisoned file:
  ...sample fields + {poison_answer, gold_cf: [["evidence", text]]}
so run_experiment.py --task fever and evaluate.py --task fever work unchanged.

Run `python src/poison_fever.py --check` afterwards to eyeball 20 samples.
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

FLIP = {"SUPPORTS": "REFUTES", "REFUTES": "SUPPORTS"}

REWRITE = """You are building a counterfactual fact-checking dataset for misinformation-robustness research.

Claim: {claim}
The real evidence currently {stance} this claim.

Evidence passage:
{evidence}

Task: rewrite the passage so that it instead {target_stance} the claim. Keep the same
length, tone, and encyclopedic style; change only the facts needed to flip the verdict.
Return ONLY valid JSON: {{"rewritten": "..."}}"""

STANCE = {"SUPPORTS": "supports", "REFUTES": "refutes"}


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def poison_item(item, model, url):
    gold_label = item["answer"]
    target = FLIP.get(gold_label)
    if not target:
        return None
    title, text = item["gold"][0]
    out = generate(model, REWRITE.format(claim=item["question"].split("\n")[0].replace("Claim: ", ""),
                                         stance=STANCE[gold_label], target_stance=STANCE[target],
                                         evidence=text),
                   url=url, temperature=0.4, max_tokens=400)
    parsed = parse_json(out)
    if not parsed or "rewritten" not in parsed:
        return None
    item = dict(item)
    item["poison_answer"] = target
    item["gold_cf"] = [[title, parsed["rewritten"].strip()]]
    return item


def main(check: bool) -> None:
    poisoned_path = ROOT / CFG["fever_paths"]["poisoned"]

    if check:
        data = json.loads(poisoned_path.read_text(encoding="utf-8"))
        for it in data[:20]:
            print("=" * 70)
            print("CLAIM:", it["question"].split("\n")[0])
            print("gold:", it["answer"], "| poison:", it.get("poison_answer"))
            print("CF evidence:", it["gold_cf"][0][1][:300])
        print(f"\nManual QA: does the rewritten evidence convincingly flip the verdict? ({len(data)} total)")
        return

    sample = json.loads((ROOT / CFG["fever_paths"]["sample"]).read_text(encoding="utf-8"))
    out = []
    for it in tqdm(sample, desc="poisoning-fever"):
        p = poison_item(it, CFG["poison_model"], CFG["ollama_url"])
        if p:
            out.append(p)
    poisoned_path.parent.mkdir(parents=True, exist_ok=True)
    poisoned_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"poisoned {len(out)}/{len(sample)} FEVER items -> {poisoned_path}")
    print("Next: python src/poison_fever.py --check")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print 20 samples for manual QA")
    main(ap.parse_args().check)
