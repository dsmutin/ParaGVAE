"""Mandatory: cite/tools.bib contains verified BibTeX entries for all integrated tools (#330)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.mandatory

EXPECTED_KEYS = {
    "meyer2018amber",
    "mcinnes2017hdbscan",
    "nissen2021vamb",
    "pedregosa2011scikitlearn",
    "li2015megahit",
    "wood2019kraken2",
    "gourle2019insilicoseq",
    "dsmutin_metametro",
    "ctlab_samovar",
}

_ENTRY_RE = re.compile(r"@(?P<kind>article|software|inproceedings|misc)\{(?P<key>[^,\s]+),", re.IGNORECASE)
_FIELD_RE = re.compile(r"^\s*(?P<name>[a-zA-Z_]+)\s*=\s*\{(?P<value>.*)\},?\s*$")
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")


def _parse_bib(text: str) -> dict[str, tuple[str, dict[str, str]]]:
    entries: dict[str, tuple[str, dict[str, str]]] = {}
    matches = list(_ENTRY_RE.finditer(text))
    for idx, match in enumerate(matches):
        kind = match.group("kind").lower()
        key = match.group("key")
        assert key not in entries, f"duplicate BibTeX key: {key}"
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = text[start:end]
        assert block.count("{") + 1 == block.count("}"), f"unbalanced braces in {key}"
        fields: dict[str, str] = {}
        for line in block.splitlines():
            m = _FIELD_RE.match(line)
            if m:
                fields[m.group("name").lower()] = m.group("value").strip()
        entries[key] = (kind, fields)
    return entries


def test_tools_bib_covers_all_integrated_tools(repo_root: Path) -> None:
    bib_path = repo_root / "cite" / "tools.bib"
    assert bib_path.is_file()
    entries = _parse_bib(bib_path.read_text(encoding="utf-8"))
    missing = EXPECTED_KEYS - set(entries)
    assert not missing, f"missing BibTeX entries: {sorted(missing)}"

    for key, (kind, fields) in entries.items():
        assert fields.get("author"), f"{key} missing author"
        assert fields.get("title"), f"{key} missing title"
        assert "tbd" not in fields["title"].lower()
        if kind == "article":
            assert fields.get("journal"), f"{key} missing journal"
            assert re.fullmatch(r"\d{4}", fields.get("year", "")), f"{key} invalid year"
            has_doi = "doi" in fields
            has_url = "url" in fields
            assert has_doi or has_url, f"{key} needs doi or url"
            if has_doi:
                assert _DOI_RE.match(fields["doi"]), f"{key} invalid DOI: {fields['doi']}"
        elif kind == "software":
            assert fields.get("url", "").startswith("https://github.com/"), f"{key} invalid software url"
