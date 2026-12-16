"""Fixes from the 2026-12-16 audit: batch deletion presets, cancel, collect, and Mac records in replace."""

from __future__ import annotations

import importlib
import subprocess
import sys

from fontTools.ttLib import TTFont

from test_string_replacers import _build_font
from test_wording import ROOT, _fontnameid, _name


def _has(font, nid: int, platform: int) -> bool:
    return any(r.nameID == nid and r.platformID == platform for r in TTFont(font)["name"].names)


def test_clean_only_removes_records_and_runs_no_replacer(tmp_path):
    font = _build_font(tmp_path / "Probe-Regular.ttf", existing={7: "Original"}, mac={1: "Probe"})
    result = _fontnameid("batch", "Clean", "-y", str(font))
    assert result.returncode == 0, result.stdout[-600:]
    assert not _has(font, 1, 1)
    assert _name(font, 7) == "Original"  # the trademark replacer did not run
    assert "Replacer" not in result.stdout


def test_legalclean_removes_the_license_records(tmp_path):
    font = _build_font(tmp_path / "Probe-Regular.ttf", existing={13: "License", 14: "https://x.example"})
    result = _fontnameid("batch", "LegalClean", "-y", str(font))
    assert result.returncode == 0, result.stdout[-600:]
    assert not _has(font, 13, 3) and not _has(font, 14, 3)


def test_answering_no_at_the_removal_prompt_stops_the_batch(tmp_path):
    font = _build_font(tmp_path / "Probe-Regular.ttf", existing={7: "Original"}, mac={1: "Probe"})
    result = subprocess.run(
        [sys.executable, "-m", "fontnameid", "batch", "NamesClean", str(font)],
        capture_output=True, text=True, cwd=ROOT, timeout=180, input="n\n",
    )
    assert result.returncode == 2, result.stdout[-600:]
    assert _has(font, 1, 1)
    assert "Replacer" not in result.stdout


def test_collecting_into_the_audited_folder_keeps_the_font(tmp_path):
    audit = importlib.import_module("fontnameid.NameID_Audit")
    font = _build_font(tmp_path / "Probe-Regular.ttf")
    ok, failed = audit.collect_offenders([str(font)], tmp_path)
    assert (ok, failed) == (1, 0)
    assert font.is_file()


def test_replace_leaves_a_mac_record_alone_when_the_text_does_not_fit(tmp_path):
    font = _build_font(tmp_path / "Probe-Regular.ttf", mac={1: "Probe"})
    result = _fontnameid("replace", "-y", "-F", "Probe", "-R", "Čapek", str(font))
    assert result.returncode == 0, result.stdout[-600:]
    assert _name(font, 1) == "Čapek"  # Windows record changed
    mac = TTFont(font)["name"].getName(1, 1, 0, 0)
    assert mac.toUnicode() == "Probe"  # Mac record left readable
    assert "can't hold" in result.stdout


def test_batch_refuses_the_retired_per_id_syntax(tmp_path):
    font = _build_font(tmp_path / "Probe-Regular.ttf", existing={8: "Original"})
    result = _fontnameid("batch", "--id8:manufacturer=Acme", "-y", str(font))
    assert result.returncode == 2  # argparse: unrecognized argument
    assert _name(font, 8) == "Original"
