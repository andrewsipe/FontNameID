#!/usr/bin/env python3
"""
Font NameID 5 Replacer Script

Replaces the nameID="5" (Version) record in font files.
Uses version string format (e.g., "Version 1.000").
Supports TTF, OTF, WOFF and WOFF2.
Can process single files, multiple files, or entire directories.
"""

import sys
import argparse
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._n_a_m_e import NameRecord

# ruff: noqa: E402

import FontCore.core_console_styles as cs
from FontCore.core_file_collector import BINARY_EXTENSIONS
from FontCore.core_nameid_replacer_base import (
    run_workflow,
    show_parsing,
    show_saved,
    show_updated,
    show_unchanged,
    show_created,
    show_warning,
    show_error,
    show_info,
    is_variable_font_binary,
    is_blank_name_value,
)
from FontCore.core_ttx_table_io import (
    deduplicate_namerecords_binary,
)

# Get the themed console singleton
console = cs.get_console()

from fontnameid.nameid_common import (
    preprocess_explicit_syntax,
)

# Labels and helpers are now imported from FontCore.core_console_styles

def construct_version_string(version):
    """Construct the version string"""
    return f"Version {version}"


def process_binary_font(
    filepath,
    version,
    string_override=None,
    dry_run=False,
    empty_fields_only=False,
):
    """Process binary font files (TTF, OTF, WOFF, WOFF2)"""
    try:
        font = TTFont(filepath, recalcTimestamp=False)
        if is_variable_font_binary(font):
            show_info("This is a Variable Font", dry_run, console)

        # Determine version to use: override > head.fontRevision > 1.000
        if version:
            version_to_use = version
        else:
            version_to_use = "1.000"
            if "head" in font and hasattr(font["head"], "fontRevision"):
                try:
                    version_val = font["head"].fontRevision
                    version_to_use = f"{version_val:.3f}"
                except (ValueError, TypeError, AttributeError):
                    version_to_use = "1.000"

        # Priority: string_override → constructed version string
        if string_override:
            new_name = string_override
        else:
            # Construct version string
            new_name = construct_version_string(version_to_use)

        if "name" not in font:
            show_warning(filepath, "No name table found", dry_run, console)
            return False

        name_table = font["name"]

        # Look for existing nameID=5 record with the specific platform/encoding
        found = False
        file_changed = False
        for record in name_table.names:
            if (
                record.nameID == 5
                and record.platformID == 3
                and record.platEncID == 1
                and record.langID == 0x409
            ):
                # Capture old value before updating
                try:
                    old_text = (
                        record.toUnicode()
                        if hasattr(record, "toUnicode")
                        else str(record.string)
                    )
                except Exception:
                    old_text = str(record.string)
                if old_text == new_name:
                    found = True
                    show_unchanged(5, filepath, old_text, dry_run, console)
                elif empty_fields_only and not is_blank_name_value(old_text):
                    found = True
                    show_unchanged(5, filepath, old_text, dry_run, console)
                else:
                    if not dry_run:
                        record.string = new_name
                    found = True
                    file_changed = True
                    show_updated(5, filepath, old_text, new_name, dry_run, console)
                break

        if not found:
            # Create new name record
            new_record = NameRecord()
            new_record.nameID = 5
            new_record.platformID = 3
            new_record.platEncID = 1
            new_record.langID = 0x409
            if not dry_run:
                new_record.string = new_name
                name_table.names.append(new_record)
            file_changed = True
            show_created(5, filepath, new_name, dry_run, console)

        # Only save if changes were made
        if file_changed:
            if not dry_run:
                # Deduplicate and save the font
                deduplicate_namerecords_binary(name_table, 5)
                font.save(filepath)
            show_saved(filepath, dry_run, console)
        font.close()
        return file_changed

    except Exception as e:
        show_error(filepath, f"Error processing font file: {e}", dry_run, console)
        return None


def process_file(
    filepath,
    version,
    string_override=None,
    dry_run=False,
    empty_fields_only=False,
):
    """Process a single font file"""
    ext = Path(filepath).suffix.lower()

    if ext not in BINARY_EXTENSIONS:
        show_warning(filepath, "Skipping unsupported file", dry_run, console)
        return False

    show_parsing(filepath, dry_run, console)

    return process_binary_font(
        filepath, version, string_override, dry_run, empty_fields_only
    )


def process_files(file_paths, script_args, batch_context=False):
    """
    Core processing logic for NameID5Replacer.

    Args:
        file_paths: List of font file paths to process
        script_args: Parsed arguments namespace
        batch_context: True when called from BatchRunner (enables quit)

    Returns:
        int: 0 for success, 1 for error, 2 for quit
    """
    # Build operations list for preflight checklist with explicit details
    operations = []
    if script_args.string:
        operations.append(
            f"Set the version string (nameID 5) to exactly: {script_args.string}"
        )
    elif script_args.version:
        operations.append(
            f"Set the version string (nameID 5) to: Version {script_args.version}"
        )
    else:
        operations.append(
            "Set the version string (nameID 5) from: the font's own revision number"
        )

    if getattr(script_args, "empty_fields_only", False):
        operations.append("Only fill the blank version string record (--empty-fields-only)")

    # Define the file processing function for this script
    def process_single_file(filepath, args, dry_run, stats=None):
        return process_file(
            filepath,
            args.version,
            args.string,
            dry_run,
            getattr(args, "empty_fields_only", False),
        )

    # Use base workflow
    result = run_workflow(
        file_paths=file_paths,
        script_args=script_args,
        process_file_fn=process_single_file,
        title="Name ID 5 Replacer",
        name_id=5,
        description="Version",
        operations=operations,
        batch_context=batch_context,
    )

    # Return appropriate format based on context
    if batch_context:
        return result  # Return dict for BatchRunner
    else:
        return result.get("exit_code", 1)  # Return int for standalone


# Flag mapping for explicit syntax (--id5:flagname=value)
SCRIPT_FLAG_MAP = {"version": "--version", "string": "-str", "str": "-str"}


def _preprocess_explicit_syntax(argv, id_num):
    return preprocess_explicit_syntax(argv, id_num, SCRIPT_FLAG_MAP)


def main():
    # Preprocess explicit syntax if present
    sys.argv = _preprocess_explicit_syntax(sys.argv, 5)

    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Set the version string (nameID 5) in font files",
        epilog="Supported formats: TTF, OTF, WOFF, WOFF2",
    )

    parser.add_argument("paths", nargs="+", help="Font files or directories to process")
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="include subfolders",
    )

    parser.add_argument(
        "--version",
        help="Override version number (e.g., '2.100'). If omitted, extracted from head.fontRevision or defaults to '1.000'",
    )

    parser.add_argument(
        "-str",
        "--string",
        help="set the version string (nameID 5) to exactly this text; other options are ignored",
    )

    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="preview only; change nothing",
    )

    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="skip the confirmation",
    )

    parser.add_argument(
        "-fp",
        "--filename-parser",
        action="store_true",
        help="accepted so the same flags work in fontnameid batch; no effect on this ID",
    )

    parser.add_argument(
        "-dmr",
        "--delete-mac-records",
        action="store_true",
        help="remove all Mac name records (platform 1) before processing",
    )

    parser.add_argument(
        "--empty-fields-only",
        action="store_true",
        dest="empty_fields_only",
        help="fill only the blank Windows English version string record (nameID 5); leave existing text alone",
    )

    args = parser.parse_args()

    # Check if fonttools is available
    import importlib.util

    if importlib.util.find_spec("fontTools") is None:
        show_error(
            "",
            "Error: fonttools is required. Install with: pip install fonttools",
            False,
            console,
        )
        sys.exit(1)

    # Call process_files with batch_context=False for standalone
    result = process_files(args.paths, args, batch_context=False)
    if result != 0:
        sys.exit(result)


class NameID5Replacer:
    """Metadata and interface for BatchRunner framework integration."""

    name_id = 5
    description = "Version"
    supported_flags = {"version", "string", "empty_fields_only"}
    process_files = staticmethod(process_files)


if __name__ == "__main__":
    main()
