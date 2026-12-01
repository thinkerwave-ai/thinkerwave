"""Download the TeleLogs troubleshooting test set and write metis/cases.jsonl for this example.

TeleLogs (NetOp team, Huawei Paris Research Center) is MIT-licensed but gated: you must request access
on its Hugging Face page, and its owners ask that the data is not re-shared. Nothing from the dataset
is stored in this repository.

    https://huggingface.co/datasets/netop/TeleLogs      (paper: https://arxiv.org/abs/2507.21974)

    export HF_TOKEN=...             # a read token from an account that has been given access
    python fetch.py
    python fetch.py --file path/to/test.json     # if you downloaded the file yourself
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from pathlib import Path

URL = "https://huggingface.co/datasets/netop/TeleLogs/resolve/main/troubleshooting/test.json"
PAGE = "https://huggingface.co/datasets/netop/TeleLogs"
MANUAL = f"""Could not download the dataset automatically.
1. Open {PAGE}, sign in and request access (it is gated).
2. Either set HF_TOKEN to a read token for that account and run this script again,
   or download troubleshooting/test.json yourself and run:  python fetch.py --file path/to/test.json
"""
INPUT_KEYS = ("question", "prompt", "input", "query")
ANSWER_KEYS = ("answer", "label", "expected", "target", "solution")
ID_KEYS = ("id", "question_id", "qid")


class _SameHostRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but never send the token to another host (the file may be served from a CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlsplit(newurl).hostname != urlsplit(req.full_url).hostname:
            new.remove_header("Authorization")
            new.headers.pop("Authorization", None)
        return new


def _first(row: dict, keys: tuple[str, ...]) -> str | None:
    for k in keys:
        if isinstance(row.get(k), (str, int)) and str(row[k]).strip():
            return k
    return None


def build_cases(rows: object) -> list[dict]:
    if isinstance(rows, dict):  # {"data": [...]} style
        rows = next((v for v in rows.values() if isinstance(v, list)), [])
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError("expected a JSON list of objects")
    ik, ak = _first(rows[0], INPUT_KEYS), _first(rows[0], ANSWER_KEYS)
    if ik is None or ak is None:
        raise ValueError(f"cannot tell which fields hold the question and the answer; fields are {sorted(rows[0])}")
    idk = _first(rows[0], ID_KEYS)
    return [{"id": str(r[idk]) if idk else str(i), "input": str(r[ik]), "expected": str(r[ak]).strip()}
            for i, r in enumerate(rows) if r.get(ik) and r.get(ak) is not None]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, help="troubleshooting/test.json that you already downloaded")
    ap.add_argument("--n", type=int, help="keep only the first N cases")
    args = ap.parse_args()
    out = Path(__file__).resolve().parent / "metis" / "cases.jsonl"
    try:
        if args.file:
            raw = args.file.read_bytes()
        else:
            token = os.environ.get("HF_TOKEN")
            if not token:
                print("HF_TOKEN is not set.\n\n" + MANUAL, file=sys.stderr)
                return 1
            req = urllib.request.Request(URL, headers={"Authorization": f"Bearer {token}"})
            opener = urllib.request.build_opener(_SameHostRedirect)
            with opener.open(req, timeout=120) as resp:
                raw = resp.read()
        cases = build_cases(json.loads(raw.decode("utf-8")))
    except urllib.error.HTTPError as exc:
        print(f"error: the server answered HTTP {exc.code}\n\n{MANUAL}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}\n\n{MANUAL}", file=sys.stderr)
        return 1
    if args.n:
        cases = cases[:args.n]
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    print(f"Wrote {len(cases)} cases to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
