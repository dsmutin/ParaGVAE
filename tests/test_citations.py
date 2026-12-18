"""Mandatory: cite/tools.bib contains valid BibTeX entries for integrated tools (#330)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.mandatory

ENTRY_RE = re.compile(r"@(\w+)\{([^,\s]+),(.*?)\n\}", re.DOTALL)
FIELD_RE = re.compile(r"^\s*(\w+)\s*=\s*\{(.+)\}\s*,?\s*$", re.MULTILINE)


def test_tools_bib_has_required_entries_and_valid_fields(repo_root: Path) -> None:
    text = (repo_root / "cite" / "tools.bib").read_text(encoding="utf-8")
    assert text.count("{") == text.count("}"), "unbalanced braces in cite/tools.bib"
    entries = {
        key: (kind.lower(), dict(FIELD_RE.findall(body)))
        for kind, key, body in ENTRY_RE.findall(text)
    }
    required = {
        "meyer2018amber",
        "mcinnes2017hdbscan",
        "nissen2021vamb",
        "pedregosa2011scikitlearn",
        "li2015megahit",
        "wood2019kraken2",
        "gourle2019insilicoseq",
        "dsmutin_metametro",
    }
    assert required.issubset(entries.keys())
    for key, (kind, fields) in entries.items():
        assert "author" in fields and fields["author"].strip(), f"{key}: missing author"
        assert "title" in fields and fields["title"].strip(), f"{key}: missing title"
        if kind == "article":
            assert "journal" in fields, f"{key}: missing journal"
            assert "year" in fields, f"{key}: missing year"
            assert "doi" in fields or "url" in fields, f"{key}: missing doi/url"
        else:
            assert "url" in fields, f"{key}: missing url"
