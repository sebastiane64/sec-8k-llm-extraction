"""Offline replay of the notebook's processing, export and archive cells."""

import hashlib
import json
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "SEC_8K_Colab.ipynb"


def cell(prefix):
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return next(code for c in cells if (code := "".join(c["source"])).startswith(prefix))


@pytest.mark.parametrize("change", ["MODEL", "PROMPT", "sample"])
def test_resume_only_matching_run(tmp_path, monkeypatch, change):
    monkeypatch.chdir(tmp_path)
    root = Path("sec_product_output")
    root.mkdir()
    legacy = root / "a.json"
    legacy.write_text("{}")
    candidates = [dict(accession=a, stock_name="XYZ", index_url="example") for a in "ab"]
    extract = Mock(return_value=([], [], [], dict(input_tokens=1, output_tokens=1)))
    ns = dict(Path=Path, hashlib=hashlib, json=json, pd=pd, zipfile=zipfile,
              ROOT=root, OUT=root, MODEL="model", PROMPT="prompt", candidates=candidates,
              download_filing=lambda meta: ("fixture", []), extract_products=extract,
              display=lambda frame: None)

    def run(limit):
        exec(cell("RUN_LIMIT =").replace("RUN_LIMIT = 200", f"RUN_LIMIT = {limit}"), ns)
        exec(cell("records ="), ns)
        exec(cell("archive =").split("from google.colab")[0], ns)
        return ns["OUT"], ns["archive"]

    original, archive = run(2)
    assert extract.call_count == 2
    assert legacy.read_text() == "{}"
    assert run(2) == (original, archive)
    assert extract.call_count == 2
    before = archive.read_bytes()
    if change != "sample":
        ns[change] += "-v2"
    limit = 1 if change == "sample" else 2
    current, new_archive = run(limit)
    assert current != original and new_archive != archive
    assert archive.read_bytes() == before
    assert extract.call_count == 2 + limit
    assert ns["summary"]["selected_filings"] == ns["summary"]["successful_filings"] == limit
    with zipfile.ZipFile(new_archive) as z:
        assert ("b.json" in z.namelist()) == (limit == 2)
