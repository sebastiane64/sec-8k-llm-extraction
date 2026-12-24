"""Exercise notebook processing and export without SEC access or API credentials."""

import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sec8k_qa import validation
from sec8k_qa.checkpoints import Experiment

A = dict(accession="001", company_name="Example", stock_name="EX",
         filing_time="2025", index_url="example")
B = dict(A, accession="002")


def save(run, meta=A):
    run.save(meta, products=[], entities=[], rejected=[], source_urls=[],
             text_characters=100, usage=dict(input_tokens=3, output_tokens=2))


def test_identity(tmp_path, monkeypatch):
    def experiment(model="m", prompt="p", filings=(A, B)):
        return Experiment(tmp_path, model, prompt, filings)

    run = experiment()
    save(run)
    assert experiment(filings=[dict(reversed(list(A.items()))), B]).load(A)
    for other in (experiment(model="x"), experiment(prompt="x"),
                  experiment(filings=[A]), experiment(filings=[B, A])):
        assert other.id != run.id
        other.path(A).write_bytes(run.path(A).read_bytes())
        assert other.records() == []
    monkeypatch.setattr(validation, "DEFAULT_BRANDS", frozenset(["example"]))
    assert experiment().id != run.id
    with pytest.raises(ValueError):
        experiment(filings=[A, A])


@pytest.mark.parametrize("bad", ["{", "null", '{"status":"success"}'])
def test_retry(tmp_path, bad):
    run = Experiment(tmp_path, "m", "p", [A, B])
    run.path(A).write_text(bad)
    assert run.load(A) is None
    save(run)
    run.path(B).write_bytes(run.path(A).read_bytes())
    assert run.load(B) is None
    record = run.load(A)
    record["usage"]["input_tokens"] = 99
    run.path(A).write_text(json.dumps(record))
    assert run.records() == []


def test_notebook_resume_and_archive(tmp_path):
    cells = json.loads((ROOT / "SEC_8K_Colab.ipynb").read_text())["cells"]
    quote = "Example launched Widget."
    product = dict(new_product="Widget", product_description="A device", evidence_quote=quote)
    calls = []

    def parse(**kwargs):
        calls.append(kwargs["model"])
        parsed = kwargs["text_format"](entities=[], products=[
            product, product, dict(product, evidence_quote="Missing")])
        return SimpleNamespace(output_parsed=parsed, status="completed",
                               usage=SimpleNamespace(input_tokens=8, output_tokens=2))

    env = dict(vars(validation), Experiment=Experiment, pd=pd, json=json, zipfile=zipfile,
               display=lambda _: None, MODEL="test", OUTPUT_ROOT=tmp_path,
               candidates=[A, B], download_filing=lambda _: (quote, []),
               client=SimpleNamespace(responses=SimpleNamespace(parse=parse)))

    def execute(index):
        exec("".join(cells[index]["source"]), env)

    execute(10)
    execute(12)
    execute(12)
    assert calls == ["test", "test"]
    assert len(env["run"].load(A)["rejected"]) == 2
    env["RUN_LIMIT"] = 1
    run = env["current_run"]()
    run.path(A).write_bytes(env["run"].path(A).read_bytes())
    (run.directory / "stray.json").write_text("invalid")
    execute(14)
    assert env["summary"]["successful_filings"] == 0
    save(run)
    execute(14)
    assert env["summary"]["selected_filings"] == 1
    assert env["summary"]["input_tokens"] == 3
    assert env["df"].empty
    with zipfile.ZipFile(env["archive"]) as archive:
        assert set(n for n in archive.namelist() if n.endswith(".json")) == {
            "manifest.json", "001.json", "run_summary.json"}
        assert json.loads(archive.read("001.json")) == run.load(A)
