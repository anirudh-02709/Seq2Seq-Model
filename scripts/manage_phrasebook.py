"""CLI for inspecting, curating, approving, rejecting, and toggling phrasebook rules.

Supports ``list``, ``approve``, ``reject``, ``enable``, ``disable``, and ``stats``
subcommands against ``data/phrasebook/active_phrasebook.json`` and
``data/phrasebook/pending_review.json`` (overrideable via ``--active-path`` and
``--pending-path``). All writes are atomic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pending_review import DEFAULT_PENDING_REVIEW_PATH, PendingReviewQueue
from src.data.phrasebook import (
    DEFAULT_PHRASEBOOK_PATH,
    ComparisonPhrasebook,
    PhrasebookEntry,
    normalize_phrase_key,
)


def _load_active(path: Path) -> ComparisonPhrasebook:
    return ComparisonPhrasebook.load(path)


def _toggle_active_entry(path: Path, phrase: str, enabled: bool) -> PhrasebookEntry:
    pb = _load_active(path)
    norm_phrase = normalize_phrase_key(phrase)
    found = False
    updated_entries: list[PhrasebookEntry] = []
    target_entry: Optional[PhrasebookEntry] = None
    for entry in pb.entries:
        if entry.phrase == norm_phrase:
            found = True
            target_entry = PhrasebookEntry(
                phrase=entry.phrase,
                canonical=entry.canonical,
                operator=entry.operator,
                require_adjacent=entry.require_adjacent,
                enabled=enabled,
                notes=entry.notes,
                not_preceded_by=entry.not_preceded_by,
            )
            updated_entries.append(target_entry)
        else:
            updated_entries.append(entry)
    if not found or target_entry is None:
        raise KeyError(f"Phrase {norm_phrase!r} not found in active phrasebook ({path}).")
    new_pb = ComparisonPhrasebook(
        entries=updated_entries, version=pb.version, max_entries=pb.max_entries
    )
    new_pb.save(path)
    return target_entry


def cmd_list(active_path: Path, pending_path: Path) -> int:
    pb = _load_active(active_path)
    queue = PendingReviewQueue(path=pending_path)
    disabled = [e for e in pb.entries if not e.enabled]
    pending = queue.list_entries(status="pending")
    conflicts = queue.find_conflicts(status="pending")

    print(f"Active Phrasebook: {len(pb)}/{pb.max_entries} entries ({len(disabled)} disabled)")
    if disabled:
        print("\nDisabled active entries:")
        for e in disabled:
            print(f"  - {e.phrase!r} -> {e.operator} ({e.canonical!r}) | {e.notes}")

    print(f"\nPending Review Queue: {len(pending)} pending entries ({len(conflicts)} conflict(s))")
    for e in pending:
        flag = " [CONFLICT]" if e["phrase"] in conflicts else ""
        print(
            f"  - {e['phrase']!r} -> {e['operator']} ({e['canonical']!r}) | "
            f"hits={e['hit_count']}{flag}"
        )
    if conflicts:
        print("\nConflicts requiring explicit --operator on approve/reject:")
        for phrase, rows in sorted(conflicts.items()):
            ops = ", ".join(f"{r['operator']} ({r['hit_count']})" for r in rows)
            print(f"  ! {phrase!r}: {ops}")
    return 0


def cmd_approve(
    active_path: Path,
    pending_path: Path,
    phrase: str,
    operator: Optional[str],
    not_preceded_by: Optional[str],
    notes: str,
) -> int:
    norm_phrase = normalize_phrase_key(phrase)
    queue = PendingReviewQueue(path=pending_path)
    matches = [
        e for e in queue.list_entries(status="pending") if e["phrase"] == norm_phrase
    ]

    resolved_op = operator
    if resolved_op is None:
        if len(matches) == 0:
            raise ValueError(
                f"No pending entry found for {norm_phrase!r}; pass --operator explicitly to add."
            )
        if len(matches) > 1:
            ops = ", ".join(f"{m['operator']} (hits={m['hit_count']})" for m in matches)
            raise ValueError(
                f"Ambiguous conflict for {norm_phrase!r} ({ops}). Pass --operator explicitly."
            )
        resolved_op = matches[0]["operator"]

    pb = _load_active(active_path)
    existing_match = next((e for e in pb.entries if e.phrase == norm_phrase), None)
    if existing_match is not None:
        if existing_match.operator != resolved_op:
            raise ValueError(
                f"Active phrasebook already maps {norm_phrase!r} to {existing_match.operator!r}, "
                f"conflicting with {resolved_op!r}."
            )
        if not existing_match.enabled:
            _toggle_active_entry(active_path, norm_phrase, enabled=True)
    else:
        pb.add_entry(
            phrase=norm_phrase,
            operator=resolved_op,
            require_adjacent="num_or_str" if resolved_op in ("=", "!=") else "num",
            enabled=True,
            notes=notes or "Promoted from pending review queue.",
            not_preceded_by=not_preceded_by,
        )
        pb.save(active_path)

    if any(m["operator"] == resolved_op for m in matches):
        queue.mark_status(norm_phrase, resolved_op, "approved")
        print(f"Approved and promoted {norm_phrase!r} -> {resolved_op!r} into {active_path}.")
    else:
        print(f"Added {norm_phrase!r} -> {resolved_op!r} into {active_path}.")
    return 0


def cmd_reject(
    pending_path: Path,
    phrase: str,
    operator: Optional[str],
) -> int:
    norm_phrase = normalize_phrase_key(phrase)
    queue = PendingReviewQueue(path=pending_path)
    matches = [
        e for e in queue.list_entries(status="pending") if e["phrase"] == norm_phrase
    ]
    resolved_op = operator
    if resolved_op is None:
        if len(matches) == 0:
            raise KeyError(f"No pending entry found for {norm_phrase!r}.")
        if len(matches) > 1:
            ops = ", ".join(f"{m['operator']} (hits={m['hit_count']})" for m in matches)
            raise ValueError(
                f"Ambiguous conflict for {norm_phrase!r} ({ops}). Pass --operator explicitly."
            )
        resolved_op = matches[0]["operator"]

    queue.mark_status(norm_phrase, resolved_op, "rejected")
    print(f"Rejected pending entry {norm_phrase!r} -> {resolved_op!r}.")
    return 0


def cmd_stats(active_path: Path, pending_path: Path) -> int:
    pb = _load_active(active_path)
    queue = PendingReviewQueue(path=pending_path)
    enabled_count = sum(1 for e in pb.entries if e.enabled)
    disabled_count = sum(1 for e in pb.entries if not e.enabled)
    all_pending = queue.list_entries(status="pending")
    approved = queue.list_entries(status="approved")
    rejected = queue.list_entries(status="rejected")
    conflicts = queue.find_conflicts(status="pending")

    print("=== PHRASEBOOK STATS ===")
    print(f"Active entries: {len(pb)}/{pb.max_entries} (enabled={enabled_count}, disabled={disabled_count})")
    print(f"Pending queue:  pending={len(all_pending)}, approved={len(approved)}, rejected={len(rejected)}, conflicts={len(conflicts)}")
    if all_pending:
        print("\nTop pending phrases (candidates to review / fold into future retraining):")
        for e in all_pending[:10]:
            flag = " [CONFLICT]" if e["phrase"] in conflicts else ""
            print(f"  - {e['phrase']!r} -> {e['operator']} (hits={e['hit_count']}){flag}")
    if approved:
        print("\nTop approved promoted phrases (candidates to fold into future retraining & retire):")
        for e in approved[:10]:
            print(f"  - {e['phrase']!r} -> {e['operator']} (hits={e['hit_count']})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage active phrasebook and pending review queue.")
    parser.add_argument("--active-path", type=Path, default=DEFAULT_PHRASEBOOK_PATH, help="Path to active phrasebook JSON.")
    parser.add_argument("--pending-path", type=Path, default=DEFAULT_PENDING_REVIEW_PATH, help="Path to pending review queue JSON.")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List active cap status, disabled entries, and pending review entries.")

    p_app = sub.add_parser("approve", help="Promote a phrase into active_phrasebook.json.")
    p_app.add_argument("--phrase", required=True, help="Normalized phrase to approve.")
    p_app.add_argument("--operator", default=None, help="SQL operator (>=, >, <=, <, =, !=). Required if conflicting.")
    p_app.add_argument("--not-preceded-by", dest="not_preceded_by", default=None, help="Optional regex guard.")
    p_app.add_argument("--notes", default="", help="Optional notes for the promoted entry.")

    p_rej = sub.add_parser("reject", help="Mark a pending entry as rejected.")
    p_rej.add_argument("--phrase", required=True, help="Normalized phrase to reject.")
    p_rej.add_argument("--operator", default=None, help="SQL operator. Required if conflicting.")

    p_en = sub.add_parser("enable", help="Enable an entry in active_phrasebook.json.")
    p_en.add_argument("--phrase", required=True, help="Normalized phrase to enable.")

    p_dis = sub.add_parser("disable", help="Disable an entry in active_phrasebook.json.")
    p_dis.add_argument("--phrase", required=True, help="Normalized phrase to disable.")

    sub.add_parser("stats", help="Print phrasebook and pending queue statistics.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return cmd_list(args.active_path, args.pending_path)
        if args.command == "approve":
            return cmd_approve(
                args.active_path,
                args.pending_path,
                phrase=args.phrase,
                operator=args.operator,
                not_preceded_by=args.not_preceded_by,
                notes=args.notes,
            )
        if args.command == "reject":
            return cmd_reject(args.pending_path, phrase=args.phrase, operator=args.operator)
        if args.command == "enable":
            entry = _toggle_active_entry(args.active_path, args.phrase, enabled=True)
            print(f"Enabled {entry.phrase!r} ({entry.operator}).")
            return 0
        if args.command == "disable":
            entry = _toggle_active_entry(args.active_path, args.phrase, enabled=False)
            print(f"Disabled {entry.phrase!r} ({entry.operator}).")
            return 0
        if args.command == "stats":
            return cmd_stats(args.active_path, args.pending_path)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
