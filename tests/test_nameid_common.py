"""Unit tests for helpers shared by the NameID replacer scripts."""

from __future__ import annotations

import sys

from fontnameid.nameid_common import (  # noqa: E402
    flag_provided,
    get_filename_part,
    preprocess_explicit_syntax,
    rewrite_deprecated_argv,
)


def test_get_filename_part_drops_extension():
    assert get_filename_part("/fonts/Probe-BoldItalic.otf") == "Probe-BoldItalic"


def test_flag_provided_checks_argv(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--family", "A"])
    assert flag_provided("-fam", "--family")
    assert not flag_provided("-m", "--modifier")


def test_deprecated_only_add_missing_maps_to_empty_fields_only():
    argv = ["x", "--only-add-missing", "-y"]
    assert rewrite_deprecated_argv(argv) == ["x", "--empty-fields-only", "-y"]


FLAG_MAP = {"manufacturer": "-man", "string": "-str"}


def test_explicit_syntax_leaves_other_ids_alone():
    argv = ["x", "--id9:designer=Jane", "-y"]
    assert preprocess_explicit_syntax(argv, 8, FLAG_MAP) == argv


def test_explicit_syntax_translates_with_equals():
    out = preprocess_explicit_syntax(["x", "--id8:manufacturer=Acme", "-y"], 8, FLAG_MAP)
    assert out == ["x", "-man", "Acme", "-y"]


def test_explicit_syntax_takes_the_next_token_as_value():
    out = preprocess_explicit_syntax(["x", "--id8:string", "Exact", "-y"], 8, FLAG_MAP)
    assert out == ["x", "-str", "Exact", "-y"]


def test_explicit_syntax_unknown_flag_is_dropped():
    out = preprocess_explicit_syntax(["x", "--id8:bogus=1", "-y"], 8, FLAG_MAP)
    assert out == ["x", "-y"]
