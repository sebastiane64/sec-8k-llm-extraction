"""Experiment-scoped filing storage. Legacy flat checkpoints are never scanned."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import validation


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        tmp.write(json.dumps(value, indent=2, allow_nan=False))
    Path(tmp.name).replace(path)


def validation_config():
    return {
        "module_sha256": digest(Path(validation.__file__).read_text(encoding="utf-8")),
        "launch_pattern": validation.LAUNCH_LANGUAGE.pattern,
        "launch_flags": validation.LAUNCH_LANGUAGE.flags,
        "brands": sorted(validation.DEFAULT_BRANDS),
    }


class Experiment:
    def __init__(self, root, model, prompt, filings):
        spec = {
            "schema_version": 1,
            "model": model,
            "prompt_sha256": digest(prompt),
            "validation": validation_config(),
            "filings": list(filings),
        }
        self._spec = canonical(spec)
        self.id = digest(self._spec)
        self.directory = Path(root) / "runs" / self.id
        self._selected = {}
        for meta in self.manifest["filings"]:
            key = meta["accession"]
            if key in ("manifest", "run_summary") or not re.fullmatch(r"[a-zA-Z0-9_-]+", key) or key in self._selected:
                raise ValueError(f"Invalid or duplicate accession {key!r}")
            self._selected[key] = meta
        self.directory.mkdir(parents=True, exist_ok=True)
        write_json(self.directory / "manifest.json", self.manifest)

    @property
    def manifest(self):
        return json.loads(self._spec)

    def path(self, meta):
        key = meta["accession"]
        if self._selected.get(key) != meta:
            raise ValueError("Filing outside experiment")
        return self.directory / f"{key}.json"

    def _identity(self, meta):
        spec = self.manifest
        return dict(experiment_id=self.id, metadata=meta, status="success",
                    model=spec["model"], prompt_sha256=spec["prompt_sha256"])

    def save(self, meta, *, products, entities, rejected, usage, source_urls, text_characters):
        record = dict(self._identity(meta), products=products, entities=entities,
                      rejected=rejected, usage=usage, source_urls=source_urls,
                      text_characters=text_characters)
        record["record_sha256"] = digest(canonical(record))
        write_json(self.path(meta), record)

    def load(self, meta):
        path = self.path(meta)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                return None
            checksum = record.pop("record_sha256", None)
            if checksum != digest(canonical(record)):
                return None
            if any(record.get(k) != v for k, v in self._identity(meta).items()):
                return None
            record["record_sha256"] = checksum
            return record
        except (FileNotFoundError, ValueError):
            return None

    def records(self):
        return [record for meta in self._selected.values()
                if (record := self.load(meta)) is not None]
