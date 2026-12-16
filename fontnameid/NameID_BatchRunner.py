#!/usr/bin/env python3
"""
NameIDBatchRunner: Run multiple NameID replacer scripts in one go with pass-through flags.

Examples:
- Run ID1, ID4, ID16, ID17 with filename parsing per-file:
  python3 NameIDBatchRunner.py --ids 1,4,16,17 -fp -- \
    "/path/A.otf" "/path/B.otf"

- Build copyright + trademark from existing nameIDs (ID 8/9 holder, ID 16 family):
  python3 NameIDBatchRunner.py --ids 0,7 --yes -- /path/to/fonts -R

- Run ID1 + ID4 only, non-interactive:
  fontnameid batch --ids 1,4 --yes -- \
    "/path/A.ttf"

Notes:
- Flags are forwarded only to scripts that support them
- ID 0/7: -d/--designer overrides rights holder; omit it to combine nameID 8 & 9
- ID 7: --family overrides trademark family; omit it to use nameID 16/1 per file
- Each script performs its own file collection and printing
"""

from __future__ import annotations

import sys
import argparse
import importlib
from typing import List, Dict
from pathlib import Path

# ruff: noqa: E402

import FontCore.core_console_styles as cs
from fontnameid.nameid_common import plural
from FontCore.core_name_attribution import (
    HELP_COPYRIGHT_CURRENT_YEAR_ARG,
    HELP_COPYRIGHT_YEAR_ARG,
    HELP_HOLDER_ARG,
)

# Get the themed console singleton
console = cs.get_console()


def _discover_scripts() -> Dict[int, str]:
    """Discover NameID#Replacer.py modules in the current directory."""
    scripts: Dict[int, str] = {}
    base = Path(__file__).resolve().parent
    try:
        for p in base.glob("NameID*Replacer.py"):
            name = p.stem  # e.g., NameID4Replacer
            # Extract the numeric portion between NameID and Replacer
            try:
                num_part = name.removeprefix("NameID").removesuffix("Replacer")
            except AttributeError:
                # Python <3.9 fallback
                num_part = name
                if num_part.startswith("NameID"):
                    num_part = num_part[len("NameID") :]
                if num_part.endswith("Replacer"):
                    num_part = num_part[: -len("Replacer")]
            try:
                nid = int(num_part)
            except Exception:
                continue
            # Try both import paths: with NameID prefix and without
            scripts[nid] = name
    except Exception as e:
        cs.StatusIndicator("error").add_message(
            f"Error discovering NameID replacer scripts: {e}"
        ).emit(console)
        sys.exit(1)

    if not scripts:
        cs.StatusIndicator("error").add_message(
            f"No NameID replacer scripts found in {base}"
        ).emit(console)
        sys.exit(1)

    return dict(sorted(scripts.items(), key=lambda kv: kv[0]))


SCRIPT_MODULES = _discover_scripts()


def _discover_script_capabilities() -> Dict[int, Dict]:
    """Auto-discover capabilities from each script's wrapper class."""
    capabilities = {}

    for id_num, module_name in SCRIPT_MODULES.items():
        try:
            mod = importlib.import_module(f"fontnameid.{module_name}")
            class_name = f"NameID{id_num}Replacer"

            if not hasattr(mod, class_name):
                cs.StatusIndicator("error").add_message(
                    f"{module_name} missing {class_name} wrapper class"
                ).emit(console)
                continue

            replacer_class = getattr(mod, class_name)
            capabilities[id_num] = {
                "name_id": getattr(replacer_class, "name_id", id_num),
                "description": getattr(replacer_class, "description", ""),
                "supported_flags": getattr(replacer_class, "supported_flags", set()),
                "process_files": getattr(replacer_class, "process_files", None),
            }
        except Exception as e:
            cs.StatusIndicator("error").add_message(
                f"Could not load {module_name}: {e}"
            ).emit(console)

    return capabilities


SCRIPT_CAPABILITIES = _discover_script_capabilities()


def _rewrite_deprecated_argv(argv: List[str]) -> List[str]:
    """Map legacy --only-add-missing to --empty-fields-only (same semantics)."""
    return ["--empty-fields-only" if a == "--only-add-missing" else a for a in argv]


# Preset configurations for common workflows
PRESETS = {
    "Names": {"ids": "1,2,3,4,5,6,16,17", "flags": ["-fp"], "deletions": []},
    "NamesClean": {
        "ids": "1,2,3,4,5,6,16,17",
        "flags": ["-fp"],
        "deletions": ["-dmr", "-fs"],
    },
    "Clean": {
        "ids": None,  # No replacer IDs - deletion only
        "flags": [],
        "deletions": ["-dmr", "-fs"],
    },
    "LegalClean": {
        "ids": None,  # No replacer IDs - deletion only
        "flags": [],
        "deletions": ["-dnr", "13", "-dnr", "14"],
    },
    "Core": {"ids": "1,4,6", "flags": [], "deletions": []},
    "Variable": {"ids": "1,4,16,17", "flags": ["-fp"], "deletions": []},
}


# Common flags supported by all/most scripts
COMMON_FLAGS = {"recursive", "dry_run"}

# Flag to argument mapping
FLAG_TO_ARGS = {
    "recursive": ["-r"],
    "dry_run": ["-n", "--dry-run"],
    "family": ["-f"],
    "modifier": ["-m"],
    "style": ["-s"],
    "slope": ["-sl"],
    "designer": ["-d"],
    "year": ["-y"],
    "currentyear": ["--current-year"],
    "vendor": ["-vid", "--vendID"],
    "version": ["-vs", "--version"],
    "postscript": ["-ps", "--postscript"],
    "empty_fields_only": ["--empty-fields-only"],
    "filename_parser": ["-fp"],
    "weight_word": ["--weight-word"],
    "weight_position": ["--weight-position"],
    "string": ["-str", "--string"],
    "subfamily": ["--subfamily"],
    "manufacturer": ["-man", "--manufacturer"],
    "description": ["-desc", "--description"],
    "vendor_url": ["-vu", "--vendor-url"],
    "designer_url": ["-du", "--designer-url"],
    "license": ["-l", "--license"],
    "license_url": ["-lu", "--license-url"],
}

def _split_ids(value: str) -> List[int]:
    value = (value or "").strip().lower()
    if value in ("all", "*"):
        return list(SCRIPT_MODULES.keys())
    tokens = [tok.strip() for tok in value.replace(";", ",").split(",") if tok.strip()]
    if not tokens:
        raise argparse.ArgumentTypeError("At least one ID required")
    out: List[int] = []
    seen: set[int] = set()
    for tok in tokens:
        try:
            n = int(tok)
        except Exception:
            raise argparse.ArgumentTypeError(f"Invalid ID value: {tok}")
        if n not in SCRIPT_MODULES:
            raise argparse.ArgumentTypeError(f"Unsupported ID: {n}")
        if n not in seen:
            out.append(n)
            seen.add(n)
    return out


def _validate_args(id_num: int, ns: argparse.Namespace) -> List[str]:
    """Validate that provided args are supported by the script. Returns list of warnings."""
    warnings = []
    supported_flags = SCRIPT_CAPABILITIES[id_num]["supported_flags"]

    # Only check for flags that were explicitly provided by the user
    # We can detect this by checking if the value is not None (since we removed defaults)
    flag_checks = [
        ("family", ns.family),
        ("modifier", ns.modifier),
        ("style", ns.style),
        ("slope", ns.slope),
        ("designer", ns.designer),
        ("year", ns.year),
        ("currentyear", ns.current_year),
        ("vendID", ns.vendID),
        ("version", ns.version),
        ("postscript", ns.postscript),
        ("empty_fields_only", ns.empty_fields_only),
        ("filename_parser", ns.filename_parser),
        ("weight_word", getattr(ns, "weight_word", None)),
        ("string", ns.string),
        ("subfamily", ns.subfamily),
        ("manufacturer", ns.manufacturer),
        ("description", ns.description),
        ("vendor_url", ns.vendor_url),
        ("designer_url", ns.designer_url),
        ("license", ns.license),
        ("license_url", ns.license_url),
    ]

    for flag, value in flag_checks:
        # Only warn if the user explicitly provided a value and flag not supported
        if value is not None and value is not False and flag not in supported_flags:
            # Don't warn about filename_parser since it's commonly provided by presets
            if flag == "filename_parser":
                continue
            flag_name = flag.replace("_", "-")
            warnings.append(
                f"ID{id_num} doesn't support --{flag_name} flag (will be ignored)"
            )

    return warnings


def _run_deletion_prepass(args: argparse.Namespace) -> int:
    """Run NameID_Deleter as a pre-pass before main processing."""
    from fontnameid import NameID_Deleter as deleter

    # Build args for deleter
    deleter_argv = ["NameID_Deleter"]

    # Add paths
    deleter_argv.extend(args.paths or [])

    # Add common flags
    if args.recursive:
        deleter_argv.append("-r")
    if args.dry_run:
        deleter_argv.append("--dry-run")
    if args.yes:
        deleter_argv.append("--yes")

    # Deletion-specific flags
    if args.delete_mac_records:
        deleter_argv.append("-dmr")
    if args.fontsquirrel:
        deleter_argv.append("-fs")
    if args.keep_windows_english:
        deleter_argv.append("-kwe")
    for nr in args.delete_namerecord:
        deleter_argv.extend(["--ids", nr])

    # Execute deleter
    old_argv = sys.argv
    sys.argv = deleter_argv

    try:
        deleter.main()
        return 0
    except SystemExit as se:
        return int(getattr(se, "code", 0) or 0)
    finally:
        sys.argv = old_argv


def _preview_operations(ids: List[int], args: argparse.Namespace) -> None:
    """Show what will be processed by each script"""
    # DRY prefix will be added automatically by StatusIndicator when dry_run=True
    # No need for separate "Dry-run preview:" message
    cs.emit("", console=console)

    # Show deletion pre-pass if requested
    needs_deletion = (
        args.delete_mac_records
        or args.fontsquirrel
        or args.delete_namerecord
        or args.keep_windows_english
    )

    if needs_deletion:
        cs.emit("NameID_Deleter will:", console=console)
        deleter_args = ["NameID_Deleter"]
        deleter_args.extend(args.paths or [])
        if args.recursive:
            deleter_args.append("-r")
        if args.dry_run:
            deleter_args.append("--dry-run")
        if args.yes:
            deleter_args.append("--yes")
        if args.delete_mac_records:
            deleter_args.append("-dmr")
        if args.fontsquirrel:
            deleter_args.append("-fs")
        if args.keep_windows_english:
            deleter_args.append("-kwe")
        for nr in args.delete_namerecord:
            deleter_args.extend(["--ids", nr])
        cs.emit(f"  Command: {' '.join(deleter_args)}", console=console)
        cs.emit("", console=console)

    # Show replacer operations
    for id_num in ids:
        cs.emit(f"NameID{id_num}Replacer will:", console=console)
        fwd_args = _build_args_for_id(id_num, args)
        cs.emit(f"  Command: {' '.join(fwd_args)}", console=console)
        cs.emit("", console=console)


def _flag_provided(short: str, long: str) -> bool:
    """Check if a flag was explicitly provided in sys.argv."""
    argv = sys.argv
    return (short in argv) or (long in argv)


def _build_args_for_id(id_num: int, ns: argparse.Namespace) -> List[str]:
    """Build the argument list a batch run forwards to one NameID script."""
    args: List[str] = []
    paths = list(ns.paths or [])

    # Get supported flags for this script
    supported_flags = SCRIPT_CAPABILITIES[id_num]["supported_flags"]

    # Handle common flags
    for flag in COMMON_FLAGS:
        if flag == "recursive" and getattr(ns, "recursive", False):
            args.extend(FLAG_TO_ARGS[flag])
        elif flag == "dry_run" and getattr(ns, "dry_run", False):
            args.extend(FLAG_TO_ARGS[flag])

    # Handle script-specific flags - only forward explicitly provided ones
    for flag in supported_flags:
        if flag == "filename_parser":
            # filename_parser is now just a boolean flag
            if getattr(ns, flag, False):
                args.extend(FLAG_TO_ARGS[flag])
        elif flag in (
            "family",
            "modifier",
            "style",
            "slope",
            "designer",
            "vendor",
            "version",
            "postscript",
            "string",
            "subfamily",
            "manufacturer",
            "description",
            "vendor_url",
            "designer_url",
            "license",
            "license_url",
            "weight_word",
            "weight_position",
        ):
            # Flags that take values - only forward if explicitly provided
            value = getattr(ns, flag, None)
            if value is not None:
                # Check if the flag was explicitly provided in argv
                flag_args = FLAG_TO_ARGS[flag]
                if len(flag_args) >= 2:
                    # Long form flag (e.g., ["--designer"])
                    if _flag_provided("", flag_args[0]):
                        args.extend(flag_args + [str(value)])
                else:
                    # Short form flag (e.g., ["-d"])
                    if _flag_provided(flag_args[0], ""):
                        args.extend(flag_args + [str(value)])
        elif flag == "year":
            # Year is an integer - only forward if explicitly provided
            value = getattr(ns, flag, None)
            if value is not None:
                flag_args = FLAG_TO_ARGS[flag]
                if len(flag_args) >= 2:
                    if _flag_provided("", flag_args[0]):
                        args.extend(flag_args + [str(value)])
                else:
                    if _flag_provided(flag_args[0], ""):
                        args.extend(flag_args + [str(value)])
        else:
            # Boolean flags - only forward if explicitly provided
            if getattr(ns, flag, False):
                flag_args = FLAG_TO_ARGS[flag]
                if len(flag_args) >= 2:
                    if _flag_provided("", flag_args[0]):
                        args.extend(flag_args)
                else:
                    if _flag_provided(flag_args[0], ""):
                        args.extend(flag_args)

    # Append paths last
    args.extend(paths)
    return args


def _run_plugin(
    module_name: str, file_paths: List[str], script_args: argparse.Namespace
) -> dict:
    """
    Run a script as a plugin by calling its process_files() function directly.

    Args:
        module_name: Name of the module to import
        file_paths: List of font file paths
        script_args: Arguments to pass to the script

    Returns:
        dict: Statistics dictionary with exit_code, updated, unchanged, errors, warnings, error_messages
    """
    # FUTURE REFACTOR CANDIDATE - Plugin discovery could be automated with module introspection
    try:
        mod = importlib.import_module(f"fontnameid.{module_name}")

        # Call process_files with batch_context=True
        return mod.process_files(file_paths, script_args, batch_context=True)

    except cs.QuitRequested:
        return {
            "exit_code": 2,
            "updated": 0,
            "unchanged": 0,
            "errors": 0,
            "warnings": [],
            "error_messages": [],
        }
    except Exception as e:
        cs.StatusIndicator("error").add_message(f"Error in {module_name}: {e}").emit(
            console
        )
        return {
            "exit_code": 1,
            "updated": 0,
            "unchanged": 0,
            "errors": 1,
            "warnings": [],
            "error_messages": [
                {
                    "name_id": 0,
                    "filepath": "",
                    "message": f"Error in {module_name}: {e}",
                }
            ],
        }


def main():
    sys.argv = _rewrite_deprecated_argv(sys.argv)

    parser = argparse.ArgumentParser(
        description="Run several name replacers in one pass. Each flag goes to the IDs that use it.",
        epilog=(
            "IDs 0 to 17, or --ids all. Presets: Names (IDs 1 to 6, 16, 17 from the filenames), "
            "NamesClean (Names, after removing Mac and FontSquirrel records), Clean (remove Mac and "
            "FontSquirrel records), LegalClean (remove nameIDs 13 and 14), Core (IDs 1, 4, 6), "
            "Variable (IDs 1, 4, 16, 17 from the filenames)."
        ),
    )

    # Check for preset mode first
    if len(sys.argv) > 1 and sys.argv[1] in PRESETS:
        preset_name = sys.argv[1]
        preset = PRESETS[preset_name]

        # Build new argv
        new_argv = [sys.argv[0]] + preset["flags"]

        # Add --ids only if preset has replacer IDs
        if preset["ids"] is not None:
            new_argv.extend(["--ids", preset["ids"]])

        # Add deletions
        new_argv.extend(preset["deletions"])

        # Add remaining args
        new_argv.extend(sys.argv[2:])

        sys.argv = new_argv

        # Build display message
        display_parts = []
        if preset["flags"]:
            display_parts.extend(preset["flags"])
        if preset["ids"] is not None:
            display_parts.extend(["--ids", preset["ids"]])
        if preset["deletions"]:
            display_parts.extend(preset["deletions"])

        cs.StatusIndicator("info").add_message(
            f"Using '{preset_name}' preset: {' '.join(display_parts)}"
        ).emit(console)

    parser.add_argument(
        "paths", nargs="*", help="Font files or directories to process"
    )
    parser.add_argument(
        "--ids", type=_split_ids, default=None, help="comma-separated IDs, or all (default: all; none when the run only removes records)"
    )
    parser.add_argument(
        "-r", "--recursive", action="store_true", help="include subfolders"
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

    # Pre-pass deletion options
    deleter_group = parser.add_argument_group("remove name records first, before the replacers run")
    deleter_group.add_argument(
        "-dmr",
        "--delete-mac-records",
        action="store_true",
        help="first remove all Mac name records (platform 1)",
    )
    deleter_group.add_argument(
        "-fs",
        "--fontsquirrel",
        action="store_true",
        help="first remove the FontSquirrel name records (nameIDs 200, 201, 202, 203, 55555)",
    )
    deleter_group.add_argument(
        "-kwe",
        "--keep-windows-english",
        action="store_true",
        help="first keep only the Windows English name records (platform 3, encoding 1, language 0x409); remove all others",
    )
    deleter_group.add_argument(
        "-dnr",
        "--delete-namerecord",
        action="append",
        default=[],
        help="first remove these nameIDs (repeatable)",
    )

    # Pass-through superset (include ID0/ID3 options as well)
    parser.add_argument(
        "--family",
        help=(
            "Family name for nameID 1, 4, and 16. For nameID 7 (trademark), "
            "overrides per-file auto-resolution (nameID 16 → 1 → filename stem)."
        ),
    )
    parser.add_argument(
        "-m",
        "--modifier",
        help="Modifier (e.g., 'Condensed', 'Extended') - used by nameID 1, 4, 17",
    )
    parser.add_argument(
        "-s",
        "--style",
        help="Style (e.g., 'Regular', 'Bold', 'Light') - used by nameID 1, 4, 17",
    )
    parser.add_argument(
        "-sl",
        "--slope",
        help="Slope (e.g., 'Italic', 'Oblique') - used by nameID 1, 4, 17",
    )
    parser.add_argument(
        "--empty-fields-only",
        action="store_true",
        dest="empty_fields_only",
        help=(
            "For supported nameIDs: create if missing and fill blank entries only; "
            "do not overwrite non-blank Windows English text"
        ),
    )
    parser.add_argument(
        "-fp",
        "--filename-parser",
        nargs="?",
        const="",
        help="Derive family/style from filenames. With optional value, use that sample path for all files; without value, derive per-file from its own path",
    )
    from fontnameid.nameid_common import add_weight_override_args

    add_weight_override_args(parser)

    # String override arguments for all scripts
    parser.add_argument(
        "-str",
        "--string",
        help="Override content with exact string (supersedes all other options). Applies to all nameIDs being processed.",
    )

    # NameID0 (Copyright) and NameID7 (Trademark) share -d/--designer
    parser.add_argument(
        "-d",
        "--designer",
        help=(
            "Rights holder for nameID 0 (copyright) and nameID 7 (trademark). "
            f"{HELP_HOLDER_ARG}"
        ),
    )
    parser.add_argument("--year", help=HELP_COPYRIGHT_YEAR_ARG)
    parser.add_argument(
        "--current-year",
        dest="current_year",
        action="store_true",
        help=HELP_COPYRIGHT_CURRENT_YEAR_ARG,
    )

    # NameID2 (Subfamily) specific arguments
    parser.add_argument(
        "--subfamily",
        help="Override auto-detected subfamily for nameID 2 (must be: Regular, Italic, Bold, or Bold Italic)",
    )

    # NameID3 (Unique Identifier) specific arguments
    parser.add_argument(
        "-vid",
        "--vendID",
        help="4-character vendor ID abbreviation (e.g., 'ADBE') for nameID 3 - also updates OS/2 achVendID",
    )
    parser.add_argument(
        "-vs",
        "--version",
        help="Font version string (e.g., '2.100') for nameID 3 and 5",
    )
    parser.add_argument(
        "-ps",
        "--postscript",
        help="PostScript font name for nameID 3 and 6 (auto-detected from filename if not provided)",
    )

    # NameID5 (Version) specific arguments
    # (uses same --version as NameID3)

    # NameID6 (PostScript) specific arguments
    # (uses same --postscript as NameID3)

    # NameID7 (Trademark): also uses --family (see above) and -d/--designer

    # NameID8 (Manufacturer) specific arguments
    parser.add_argument(
        "-man",
        "--manufacturer",
        help="Manufacturer name",
    )

    # NameID9 (Designer): -d/--designer sets nameID 9 text when --ids includes 9

    # NameID10 (Description) specific arguments
    parser.add_argument(
        "-desc",
        "--description",
        help="Description text",
    )

    # NameID11 (Vendor URL) specific arguments
    parser.add_argument(
        "-vu",
        "--vendor-url",
        help="Vendor URL",
    )

    # NameID12 (Designer URL) specific arguments
    parser.add_argument(
        "-du",
        "--designer-url",
        help="Designer URL",
    )

    # NameID13 (License Description) specific arguments
    parser.add_argument(
        "-l",
        "--license",
        help="License description text",
    )

    # NameID14 (License URL) specific arguments
    parser.add_argument(
        "-lu",
        "--license-url",
        help="License URL",
    )

    args = parser.parse_args()

    # Check if any deleter flags are set
    needs_deletion = (
        args.delete_mac_records
        or args.fontsquirrel
        or args.delete_namerecord
        or args.keep_windows_english
    )

    # No --ids means every replacer, unless the run only asked to remove records
    if args.ids is None:
        args.ids = [] if needs_deletion else list(SCRIPT_MODULES.keys())

    # Check if this is a deletion-only operation (no replacer IDs)
    is_deletion_only = not args.ids or len(args.ids) == 0

    # Display header
    cs.fmt_header("NameID Batch Runner", console=console)
    cs.emit("")

    # Run deletion pre-pass if requested
    if needs_deletion:
        deletion_ops = []
        if args.delete_mac_records:
            deletion_ops.append("Macintosh records")
        if args.fontsquirrel:
            deletion_ops.append("FontSquirrel records")
        if args.keep_windows_english:
            deletion_ops.append("non-Windows/English/Latin records")
        if args.delete_namerecord:
            deletion_ops.append(f"nameID {', '.join(args.delete_namerecord)}")

        cs.StatusIndicator("info").add_message(
            f"Running deletion pre-pass: {', '.join(deletion_ops)}"
        ).emit(console)
        cs.emit("", console=console)
        deletion_code = _run_deletion_prepass(args)
        if deletion_code == 2:
            cs.StatusIndicator("info").add_message(
                "Canceled. No replacers were run."
            ).emit(console)
            sys.exit(2)
        if deletion_code != 0:
            cs.StatusIndicator("warning").add_message(
                "Removing name records ran into problems"
            ).emit(console)
            if is_deletion_only:
                sys.exit(deletion_code)
        cs.emit("", console=console)

        # Add session separator only if we're also running replacers
        if not is_deletion_only:
            cs.emit("=" * 80, console=console)
            cs.StatusIndicator("info").add_message(
                "Starting NameID Replacer Processing"
            ).emit(console)
            cs.emit("=" * 80, console=console)
            cs.emit("", console=console)

    # Handle deletion-only operations
    if is_deletion_only:
        cs.StatusIndicator("success").add_message(
            "Deletion-only operation completed successfully!"
        ).emit(console)
        return

    # Validate before running replacers
    all_warnings = []
    for id_num in args.ids:
        warnings = _validate_args(id_num, args)
        all_warnings.extend(warnings)

    if all_warnings:
        cs.StatusIndicator("warning").add_message("Configuration warnings:").emit(
            console
        )
        for warn in all_warnings:
            cs.emit(f"  • {warn}", console=console)
        cs.emit("", console=console)

    # Show dry-run preview if requested
    if args.dry_run:
        _preview_operations(args.ids, args)

    # Show which scripts will be run
    if len(args.ids) > 1:
        cs.StatusIndicator("info").add_message(
            f"Running {cs.fmt_count(len(args.ids))} NameID replacer scripts: {', '.join(f'ID{id_num}' for id_num in args.ids)}"
        ).emit(console)
        cs.emit("")
    else:
        cs.StatusIndicator("info").add_message(
            f"Running NameID{args.ids[0]}Replacer"
        ).emit(console)
        cs.emit("")
    # Collect statistics from each script
    script_stats = {}
    exit_code = 0

    for id_num in args.ids:
        module_name = SCRIPT_MODULES[id_num]
        stats = _run_plugin(module_name, args.paths, args)
        script_stats[id_num] = stats
        ec = stats.get("exit_code", 0)
        err_n = stats.get("errors", 0)
        if ec == 2:
            exit_code = 2
        elif ec == 1 or err_n > 0:
            exit_code = max(exit_code, 1)
        else:
            exit_code = max(exit_code, ec)

        # If script returned quit code (2), break out of the loop
        if stats.get("exit_code") == 2:
            cs.StatusIndicator("info").add_message(
                "Batch operation cancelled by user"
            ).emit(console)
            break

    # Display comprehensive summary
    cs.emit("", console=console)
    cs.fmt_header("Batch Run Summary", console=console)
    cs.emit("", console=console)

    for id_num, stats in script_stats.items():
        status = "✓" if stats["exit_code"] == 0 else "✗"
        cs.emit(
            f"{status} ID{id_num}: "
            + cs.fmt_run_sentence(stats["updated"], stats["unchanged"], stats["errors"], stats.get("skipped", 0), dry_run=bool(getattr(args, "dry_run", False))),
            console=console,
        )

    # Collect and group warnings by type
    all_warnings = {}  # {warning_type: {filepath: message}}
    all_errors = {}  # {filepath: message}

    for id_num, stats in script_stats.items():
        # Collect warnings
        for warning in stats.get("warnings", []):
            warning_type = warning.get("type", "general")
            filepath = warning["filepath"]
            message = warning["message"]

            if warning_type not in all_warnings:
                all_warnings[warning_type] = {}
            all_warnings[warning_type][filepath] = message

        # Collect errors
        for error in stats.get("error_messages", []):
            filepath = error["filepath"]
            message = error["message"]
            all_errors[filepath] = message

    # Display grouped warnings
    if all_warnings:
        cs.emit("", console=console)
        for warning_type, files in all_warnings.items():
            cs.emit(
                f"{warning_type.replace('_', ' ').title()} ({plural(len(files), 'file')}):",
                console=console,
            )
            for filepath, message in files.items():
                cs.emit(f"  {filepath}", console=console)
                cs.emit(f"    - {message}", console=console)

    # Display grouped errors
    if all_errors:
        cs.emit("", console=console)
        cs.emit(f"Problems ({len(all_errors)}):", console=console)
        for filepath, message in all_errors.items():
            cs.emit(f"  {filepath}", console=console)
            cs.emit(f"    - {message}", console=console)

    # Overall status
    cs.emit("", console=console)
    if exit_code == 0:
        cs.StatusIndicator("success").add_message(
            "Batch run completed successfully"
        ).emit(console)
    else:
        cs.StatusIndicator("warning").add_message(
            f"Batch run completed with some issues {cs.fmt_field('exit code', exit_code)}"
        ).emit(console)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
