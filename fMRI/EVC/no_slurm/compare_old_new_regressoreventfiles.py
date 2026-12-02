#!/usr/bin/env python3
"""Compare EVCLoc EVs/confounds in exclude/new vs exclude/old (SYNCHRONY_min_seen).

For each TRUE subject, check task-EVCLoc files under ses-V2 (TLBR, TRBL,
buttonPress, confounds, plus any extra *EVCLoc* txt). Print a line only when a
file is missing on one side or the two copies differ.

Then copy EVCLoc files from exclude/new into derivatives/regressoreventfiles
(the tree 03/04 read). Use --no-copy to compare only.

Usage (Wish):
  python3 compare_old_new_regressoreventfiles.py
"""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from demo_paths import BIDS_ROOT as _DP_BIDS, SUBJECT_CSV as _DP_SUBCSV  # noqa: E402

SESSION = "ses-V2"
COLUMN = "SYNCHRONY_min_seen"
EVC_TASK = "task-EVCLoc_run-1"
EVENT_TYPES = ("TLBR", "TRBL", "buttonPress")


def is_evc_rel(rel: str) -> bool:
    return "EVCLoc" in Path(rel).name


def expected_evc_rels(sub_id: str) -> list[str]:
    evs = [f"{sub_id}_{SESSION}_{EVC_TASK}_{ev}_EV.txt" for ev in EVENT_TYPES]
    conf = f"confound_event_files/{sub_id}_{SESSION}_{EVC_TASK}_confounds.txt"
    return evs + [conf]


def load_subjects(csv_path: Path) -> list[str]:
    df = pd.read_csv(csv_path, sep=None, engine="python")
    if "sub_code" not in df.columns and len(df.columns) == 1 and ";" in str(df.columns[0]):
        df = pd.read_csv(csv_path, sep=";")
    if "sub_code" not in df.columns:
        raise ValueError(f"missing sub_code in {csv_path}")
    if COLUMN not in df.columns:
        raise ValueError(f"missing {COLUMN} in {csv_path}")
    mask = df[COLUMN].astype(str).str.upper().eq("TRUE")
    return [str(x) for x in df.loc[mask, "sub_code"].tolist()]


def list_rel_files(ses_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not ses_dir.is_dir():
        return out
    for path in ses_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(ses_dir).as_posix()
            if is_evc_rel(rel):
                out[rel] = path
    return out


def report(sub_id: str, status: str, rel: str) -> None:
    print(f"{sub_id}\t{status}\t{rel}")


def compare_subject(code: str, new_root: Path, old_root: Path) -> int:
    sub_id = f"sub-{code}"
    new_ses = new_root / sub_id / SESSION
    old_ses = old_root / sub_id / SESSION
    new_files = list_rel_files(new_ses)
    old_files = list_rel_files(old_ses)
    n_issues = 0
    rels = set(expected_evc_rels(sub_id)) | set(new_files) | set(old_files)

    for rel in sorted(rels):
        in_new = rel in new_files
        in_old = rel in old_files
        if in_new and not in_old:
            report(sub_id, "ONLY_NEW", rel)
            n_issues += 1
        elif in_old and not in_new:
            report(sub_id, "ONLY_OLD", rel)
            n_issues += 1
        elif not in_new and not in_old:
            report(sub_id, "MISSING_BOTH", rel)
            n_issues += 1
        elif not filecmp.cmp(new_files[rel], old_files[rel], shallow=False):
            report(sub_id, "DIFFER", rel)
            n_issues += 1
    return n_issues


def _assert_canonical_dest(dest_root: Path) -> None:
    norm = dest_root.resolve().as_posix().rstrip("/")
    if "/exclude/" in norm:
        raise ValueError(
            "destination must be derivatives/regressoreventfiles, not exclude/: "
            f"{dest_root}"
        )
    if not norm.endswith("/derivatives/regressoreventfiles"):
        raise ValueError(
            "destination must be .../derivatives/regressoreventfiles: "
            f"{dest_root}"
        )


def copy_subject(code: str, new_root: Path, dest_root: Path, dry_run: bool) -> tuple[int, int]:
    """Copy EVCLoc files from new → dest. Returns (n_copied, n_missing_in_new)."""
    sub_id = f"sub-{code}"
    new_ses = new_root / sub_id / SESSION
    dest_ses = dest_root / sub_id / SESSION
    new_files = list_rel_files(new_ses)
    rels = set(expected_evc_rels(sub_id)) | set(new_files)
    n_copied = 0
    n_missing = 0
    for rel in sorted(rels):
        src = new_files.get(rel)
        if src is None:
            print(f"{sub_id}\tSKIP_COPY\t{rel}", file=sys.stderr)
            n_missing += 1
            continue
        dest = dest_ses / rel
        if dry_run:
            print(f"{sub_id}\tWOULD_COPY\t{rel}", file=sys.stderr)
            n_copied += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        n_copied += 1
    return n_copied, n_missing


def main() -> int:
    bids = Path(os.environ.get("BIDS_ROOT", str(_DP_BIDS)))
    p = argparse.ArgumentParser(
        description=(
            "Compare EVCLoc files in exclude/new vs exclude/old, then copy "
            "from new to derivatives/regressoreventfiles."
        )
    )
    p.add_argument(
        "--new-root",
        default=os.environ.get(
            "NEW_REGRESSOR_ROOT",
            str(bids / "derivatives/exclude/new/regressoreventfiles"),
        ),
    )
    p.add_argument(
        "--old-root",
        default=os.environ.get(
            "OLD_REGRESSOR_ROOT",
            str(bids / "derivatives/exclude/old/regressoreventfiles"),
        ),
    )
    p.add_argument("--subject-csv", default=os.environ.get("SUBJECT_CSV", str(_DP_SUBCSV)))
    p.add_argument(
        "--dest-root",
        default=os.environ.get(
            "REGRESSOR_EVENT_ROOT",
            str(bids / "derivatives/regressoreventfiles"),
        ),
        help="canonical tree used by EVC 03/04 (default: derivatives/regressoreventfiles)",
    )
    p.add_argument("--no-copy", action="store_true", help="compare only; do not copy")
    p.add_argument("--dry-run", action="store_true", help="print WOULD_COPY; do not write")
    args = p.parse_args()

    new_root = Path(args.new_root)
    old_root = Path(args.old_root)
    dest_root = Path(args.dest_root)
    csv_path = Path(args.subject_csv)
    if not csv_path.is_file():
        print(f"ERROR: subject CSV not found: {csv_path}", file=sys.stderr)
        return 1
    try:
        _assert_canonical_dest(dest_root)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if dest_root.resolve() == new_root.resolve():
        print("ERROR: dest-root is the same as new-root", file=sys.stderr)
        return 1

    subjects = load_subjects(csv_path)
    print(
        f"# SYNCHRONY_min_seen TRUE n={len(subjects)}\n"
        f"# new={new_root}\n"
        f"# old={old_root}\n"
        f"# dest={dest_root}",
        file=sys.stderr,
    )

    n_issue_files = 0
    n_issue_subj = 0
    n_copied = 0
    n_missing_src = 0
    for code in subjects:
        n = compare_subject(code, new_root, old_root)
        if n:
            n_issue_subj += 1
            n_issue_files += n
        if not args.no_copy:
            c, m = copy_subject(code, new_root, dest_root, dry_run=args.dry_run)
            n_copied += c
            n_missing_src += m

    print(
        f"# subjects_with_issues={n_issue_subj}/{len(subjects)} "
        f"issue_lines={n_issue_files}",
        file=sys.stderr,
    )
    if not args.no_copy:
        action = "would_copy" if args.dry_run else "copied"
        print(
            f"# {action}={n_copied} missing_in_new={n_missing_src} dest={dest_root}",
            file=sys.stderr,
        )
    return 1 if n_issue_files or n_missing_src else 0


if __name__ == "__main__":
    sys.exit(main())
