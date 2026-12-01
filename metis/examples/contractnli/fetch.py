"""Download ContractNLI and write metis/cases.jsonl for this example (one case per contract and hypothesis).

ContractNLI (Koreeda and Manning, 2021) is released under CC BY 4.0: https://stanfordnlp.github.io/contract-nli/
Nothing from the dataset is stored in this repository; this script fetches it from the authors' site.

    python fetch.py                 # test split, 360 cases sampled with seed 0
    python fetch.py --n 100 --split dev
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
MANUAL = f"""Could not download the dataset automatically.
Download {URL} yourself, unzip it, and run:
    python fetch.py --file path/to/test.json
"""
CHOICES = {"Entailment", "Contradiction", "NotMentioned"}


def build_cases(data: dict, n: int, seed: int) -> list[dict]:
    labels = data["labels"]
    cases = []
    for doc in data["documents"]:
        annotations = doc["annotation_sets"][0]["annotations"]
        for key, ann in annotations.items():
            if ann.get("choice") not in CHOICES or key not in labels:
                continue
            text = (f"Hypothesis: {labels[key]['hypothesis']}\n\n"
                    f"Agreement:\n{doc['text']}\n\n"
                    "Does the agreement entail the hypothesis, contradict it, or not mention it? "
                    "Answer Entailment, Contradiction or NotMentioned.")
            cases.append({"id": f"{doc['id']}-{key}", "input": text, "expected": ann["choice"]})
    random.Random(seed).shuffle(cases)
    return cases[:n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("train", "dev", "test"), default="test")
    ap.add_argument("--n", type=int, default=360, help="cases to keep (default 360)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--file", type=Path, help="a ContractNLI JSON file you already downloaded")
    args = ap.parse_args()
    out = Path(__file__).resolve().parent / "metis" / "cases.jsonl"
    try:
        if args.file:
            data = json.loads(args.file.read_text(encoding="utf-8"))
        else:
            print(f"Downloading {URL} ...")
            with urllib.request.urlopen(URL, timeout=120) as resp:  # noqa: S310  (fixed https URL)
                blob = resp.read()
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                name = next(n for n in z.namelist() if n.endswith(f"{args.split}.json"))
                data = json.loads(z.read(name).decode("utf-8"))
        cases = build_cases(data, args.n, args.seed)
    except (OSError, ValueError, KeyError, StopIteration, zipfile.BadZipFile) as exc:
        print(f"error: {type(exc).__name__}: {exc}\n\n{MANUAL}", file=sys.stderr)
        return 1
    if not cases:
        print("error: no cases found in that file\n\n" + MANUAL, file=sys.stderr)
        return 1
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    print(f"Wrote {len(cases)} cases to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
