"""JUnit XML for `metis compare --junit`: one testcase per case; a broken case is a failure."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from metis.compare import CompareReport

_BAD = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


def _clean(s: str) -> str:
    return _BAD.sub("", s)


def junit_xml(report: CompareReport) -> bytes:
    suite = ET.Element("testsuite", name="metis.compare", tests=str(len(report.per_case) + len(report.dropped)),
                       failures=str(len(report.broken)), errors=str(sum(v == "run failed" for v in report.dropped_reason.values())),
                       skipped=str(sum(v == "not run" for v in report.dropped_reason.values())))
    for row in report.per_case:
        tc = ET.SubElement(suite, "testcase", classname="metis.compare", name=_clean(row.case_id))
        if row.change == "broken":
            msg = f"broken: A was right, B is {row.b_outcome}"
            f = ET.SubElement(tc, "failure", message=msg, type="broken")
            f.text = _clean(f"expected: {row.expected}\nA answers: {' | '.join(row.a_answers)}\n"
                            f"B answers: {' | '.join(row.b_answers)}")
    for cid in report.dropped:
        tc = ET.SubElement(suite, "testcase", classname="metis.compare", name=_clean(cid))
        if report.dropped_reason.get(cid) == "run failed":
            ET.SubElement(tc, "error", message="run failed", type="run_failed")
        else:
            ET.SubElement(tc, "skipped", message="not run")
    ET.indent(suite)
    return ET.tostring(suite, encoding="utf-8", xml_declaration=True)


def write_junit(report: CompareReport, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(junit_xml(report))
    os.replace(tmp, path)
