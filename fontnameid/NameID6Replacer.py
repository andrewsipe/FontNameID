#!/usr/bin/env python3
"""
Font Name Replacer Script

Replaces the nameID="6" record in font files with the filename.
Allows override with custom postscript name.
Supports TTF, OTF, WOFF and WOFF2.
Can process single files, multiple files, or entire directories.
"""

import re
import sys
import argparse
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._n_a_m_e import NameRecord

# ruff: noqa: E402

import FontCore.core_console_styles as cs
from FontCore.core_nameid_replacer_base import (
    run_workflow,
    show_warning,
    show_unchanged,
    show_updated,
    show_created,
    show_saved,
    show_error,
    show_info,
    show_preview,
    show_parsing,
    is_blank_name_value,
)
from FontCore.core_name_policies import (
    sanitize_postscript,
    sync_cff_names_binary,
)
from FontCore.core_variable_font_detection import (
    is_variable_font_binary,
)
from FontCore.core_ttx_table_io import (
    deduplicate_namerecords_binary,
)
from FontCore.core_file_collector import BINARY_EXTENSIONS

# Get the themed console singleton
console = cs.get_console()

from fontnameid.nameid_common import (
    is_italic_binary as _is_italic_binary,
    preprocess_explicit_syntax,
)


def get_postscript_name_from_filename(filepath):
    """Extract PostScript name from filename (without extension) without truncation"""
    filename = Path(filepath).stem
    # Only remove spaces for PostScript names, keep hyphens and underscores, do not truncate
    return filename.replace(" ", "")


"""PostScript sanitization imported from FontCore.core_name_policies.sanitize_postscript"""



def process_binary_font(
    filepath,
    postscript_override,
    fontname_override=None,
    is_variable: bool = False,
    variable_family_override: str | None = None,
    string_override: str | None = None,
    dry_run=False,
    empty_fields_only=False,
):
    """Process binary font files (TTF, OTF, WOFF, WOFF2)"""
    try:
        font = TTFont(filepath, recalcTimestamp=False)
        if is_variable_font_binary(font):
            show_info("This is a Variable Font", dry_run, console)

        if "name" not in font:
            show_warning(filepath, "No name table found", dry_run, console)
            return False

        name_table = font["name"]

        # Priority: string_override → variable_family_override → fontname_override → postscript_override → stem
        # Only honor variable base when explicitly passed to this script
        if string_override:
            new_name = string_override
        elif is_variable and variable_family_override is not None:
            is_italic = _is_italic_binary(font)
            base = variable_family_override
            new_name = sanitize_postscript(
                f"{base}-{'VariableItalic' if is_italic else 'Variable'}"
            )
        elif fontname_override:
            new_name = sanitize_postscript(fontname_override)
        elif postscript_override:
            new_name = sanitize_postscript(postscript_override)
        else:
            if is_variable_font_binary(font):
                # A variable font's PostScript name is its house-form filename stem (what fontrenamer writes), so ID6
                # and the filename agree whichever tool runs first. Falls back to the current stem.
                from FontCore.core_nameid_replacer_base import variable_house_stem

                stem = variable_house_stem(filepath) or get_postscript_name_from_filename(filepath)
                new_name = sanitize_postscript(stem)
            else:
                new_name = sanitize_postscript(
                    get_postscript_name_from_filename(filepath)
                )

        # Look for existing nameID=6 record with the specific platform/encoding
        found = False
        file_changed = False
        for record in name_table.names:
            if (
                record.nameID == 6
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
                    show_unchanged(6, filepath, old_text, dry_run, console)
                elif empty_fields_only and not is_blank_name_value(old_text):
                    found = True
                    show_unchanged(6, filepath, old_text, dry_run, console)
                else:
                    record.string = new_name
                    found = True
                    file_changed = True
                    show_updated(6, filepath, old_text, new_name, dry_run, console)
                break

        if not found:
            # Create new name record
            new_record = NameRecord()
            new_record.nameID = 6
            new_record.platformID = 3
            new_record.platEncID = 1
            new_record.langID = 0x409
            new_record.string = new_name
            name_table.names.append(new_record)
            file_changed = True
            show_created(6, filepath, new_name, dry_run, console)

        # Apps build a variable font's instance names from this prefix. Without one they use nameID 16, which upright and
        # italic files share.
        if is_variable_font_binary(font):
            prefix = re.sub(r"[^A-Za-z0-9]", "", name_table.getName(6, 3, 1, 0x409).toUnicode())
            old_prefixes = [r.toUnicode() for r in name_table.names if r.nameID == 25]
            if set(old_prefixes) != {prefix} and not (empty_fields_only and any(old_prefixes)):
                name_table.removeNames(nameID=25)
                name_table.setName(prefix, 25, 3, 1, 0x409)
                file_changed = True
                if old_prefixes:
                    show_updated(25, filepath, old_prefixes[0], prefix, dry_run, console)
                else:
                    show_created(25, filepath, prefix, dry_run, console)

        # Only save if changes were made
        if file_changed:
            if not dry_run:
                # Deduplicate and sync CFF/CFF2 names before saving
                deduplicate_namerecords_binary(name_table, 6)
                try:
                    sync_cff_names_binary(font)
                    # Also ensure PostScript FontName in CFF table matches constructed name
                    # (binary path)
                    # Already covered by sync_cff_names_binary via ID6, but keep comment for clarity
                except Exception:
                    pass
                font.save(filepath)
            show_saved(filepath, dry_run, console)
        font.close()
        return file_changed

    except Exception as e:
        show_error(filepath, f"Error processing font file: {e}", dry_run, console)
        return None


def process_file(
    filepath,
    postscript_override,
    fontname_override=None,
    is_variable: bool = False,
    variable_family_override: str | None = None,
    string_override: str | None = None,
    dry_run=False,
    empty_fields_only=False,
):
    """Process a single font file"""
    ext = Path(filepath).suffix.lower()

    if ext not in BINARY_EXTENSIONS:
        show_warning(filepath, "Skipping unsupported file", dry_run, console)
        return False

    # Show preview label in dry-run mode
    if dry_run:
        show_preview(filepath, dry_run, console)

    show_parsing(filepath, dry_run, console)

    return process_binary_font(
        filepath,
        postscript_override,
        fontname_override,
        is_variable,
        variable_family_override,
        string_override,
        dry_run,
        empty_fields_only,
    )


def process_files(file_paths, script_args, batch_context=False):
    """
    Core processing logic for NameID6Replacer.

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
            f"Set the PostScript name (nameID 6) to exactly: {script_args.string}"
        )
    else:
        if script_args.postscript:
            operations.append(
                f"Set the PostScript name (nameID 6) to: {script_args.postscript}"
            )
        else:
            operations.append(
                "Set the PostScript name (nameID 6) from: the filename"
            )

    operations.append("Give variable fonts a matching prefix for instance names (nameID 25)")

    if getattr(script_args, "empty_fields_only", False):
        operations.append("Only fill the blank PostScript name record (--empty-fields-only)")

    # Define the file processing function for this script
    def process_single_file(filepath, args, dry_run, stats=None):
        return process_file(
            filepath,
            args.postscript,
            None,
            is_variable=False,
            variable_family_override=None,
            string_override=args.string,
            dry_run=dry_run,
            empty_fields_only=getattr(args, "empty_fields_only", False),
        )

    # Use base workflow
    result = run_workflow(
        file_paths=file_paths,
        script_args=script_args,
        process_file_fn=process_single_file,
        title="Name ID 6 Replacer",
        name_id=6,
        description="PostScript Name",
        operations=operations,
        batch_context=batch_context,
    )

    # Return appropriate format based on context
    if batch_context:
        return result  # Return dict for BatchRunner
    else:
        return result.get("exit_code", 1)  # Return int for standalone


# Flag mapping for explicit syntax (--id6:flagname=value)
SCRIPT_FLAG_MAP = {
    "postscript": "--postscript",
    "ps": "--postscript",
    "string": "-str",
    "str": "-str",
}


def _preprocess_explicit_syntax(argv, id_num):
    return preprocess_explicit_syntax(argv, id_num, SCRIPT_FLAG_MAP)


def main():
    # Preprocess explicit syntax if present
    sys.argv = _preprocess_explicit_syntax(sys.argv, 6)

    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Set the PostScript name (nameID 6) in font files from the filename",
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
        "-ps",
        "--postscript",
        help="Override postscript name (instead of using filename)",
    )

    parser.add_argument(
        "-str",
        "--string",
        help="set the PostScript name (nameID 6) to exactly this text; other options are ignored",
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
        help="fill only the blank Windows English PostScript name record (nameID 6); leave existing text alone",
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


class NameID6Replacer:
    """Metadata and interface for BatchRunner framework integration."""

    name_id = 6
    description = "PostScript"
    supported_flags = {"postscript", "string", "empty_fields_only"}
    process_files = staticmethod(process_files)


if __name__ == "__main__":
    main()
