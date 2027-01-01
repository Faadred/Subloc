"""Validate JSONL training/distillation files against Subloc's v3 subtitle translation invariants.

Uses Subloc's own runtime parsing and language primitives (`subloc.translate._items`,
`subloc.translate._targets`, `subloc.translate.anchored`, `subloc.langs._ARABIC_LETTERS`,
and `subloc.langs.fixed_name`) so training data stays 100% aligned with inference.

Usage (from the repository root, using Subloc's existing `.venv`):
    .venv\\Scripts\\python Finetune\\scripts\\schema_validator.py Finetune\\data\\processed\\train_sft.jsonl
    .venv\\Scripts\\python Finetune\\scripts\\schema_validator.py path\\to\\data.jsonl --json
    .venv\\Scripts\\python Finetune\\scripts\\schema_validator.py raw.jsonl --write-clean clean.jsonl
    .venv\\Scripts\\python Finetune\\scripts\\schema_validator.py raw.jsonl --write-rejected bad.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Allow running directly as `python Finetune/scripts/schema_validator.py ...` without PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from subloc.langs import _ARABIC_LETTERS, fixed_name  # noqa: E402
from subloc.translate import _items, _targets, anchored  # noqa: E402

# Persian/Urdu letters disallowed in standard Arabic subtitles (synced with subloc.langs._ARABIC_LETTERS + چ).
PERSIAN_CHARS: frozenset[str] = frozenset(chr(code) for code in _ARABIC_LETTERS) | {"\u0686"}

_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']*")
_FOLLOWED_BY_DIGIT_RE = re.compile(r"\s+[A-Za-z0-9\-]*\d")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?|```$", flags=re.M)
_SYSTEM_TGT_RE = re.compile(r"into\s+([A-Za-z][A-Za-z\s\(\)]+?)\.", flags=re.I)


@dataclass(frozen=True)
class ValidatorConfig:
    """Thresholds for automated subtitle quality checks."""

    min_src_chars: int = 25
    min_ratio: float = 0.30
    max_ratio: float = 3.00
    cjk_min_src_chars: int = 10
    cjk_min_ratio: float = 0.70
    cjk_max_ratio: float = 6.50
    require_src_echo: bool = True


@dataclass(frozen=True)
class ValidationIssue:
    """A single invariant violation detected in a JSONL record."""

    code: str
    message: str
    cue_id: int | None = None


@dataclass
class RecordResult:
    """Validation outcome for one JSONL line (one Subloc translation batch)."""

    line_number: int
    valid: bool
    cue_count: int
    tgt_code: str | None
    issues: list[ValidationIssue] = field(default_factory=list)


@dataclass
class ValidationSummary:
    """Aggregate report across a JSONL dataset file."""

    path: str
    total_records: int
    valid_records: int
    invalid_records: int
    total_cues: int
    pass_rate: float
    issue_counts: dict[str, int]
    sample_failures: list[dict[str, Any]]


def extract_input_cues(user_content: str) -> list[dict[str, Any]]:
    """Extract per-line JSON cue objects from a Subloc `_user()` prompt string."""
    cues: list[dict[str, Any]] = []
    for raw_line in user_content.splitlines():
        line = raw_line.strip()
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("id"), int) and isinstance(obj.get("text"), str):
            cues.append(obj)
    return cues


def infer_tgt_code(record: dict[str, Any], system_content: str) -> str | None:
    """Infer ISO target language code from record metadata or the Subloc system prompt."""
    meta = record.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("tgt_code"), str) and meta["tgt_code"].strip():
        return meta["tgt_code"].strip().lower()
    if isinstance(record.get("tgt_code"), str) and record["tgt_code"].strip():
        return record["tgt_code"].strip().lower()
    match = _SYSTEM_TGT_RE.search(system_content)
    if match:
        name = match.group(1).strip().lower()
        if name == "arabic":
            return "ar"
        return name
    return None


def find_persian_chars(text: str) -> list[str]:
    """Return sorted unique Persian/Urdu characters found in Arabic subtitle output."""
    return sorted({ch for ch in text if ch in PERSIAN_CHARS})


def find_latin_leaks(text: str) -> list[str]:
    """Find disallowed Latin words in Arabic output while allowing alphanumeric model/product codes."""
    leaks: list[str] = []
    for match in _LATIN_TOKEN_RE.finditer(text):
        token = match.group(0)
        if fixed_name(token) is not None or re.search(r"\d", token):
            continue
        if _FOLLOWED_BY_DIGIT_RE.match(text[match.end() :]):
            continue
        if len(token) >= 2:
            leaks.append(token)
    return leaks


def _is_cjk_dense(text: str) -> bool:
    non_space = re.sub(r"\s+", "", text)
    if not non_space:
        return False
    cjk_count = len(_CJK_RE.findall(non_space))
    return (cjk_count / len(non_space)) >= 0.40


def _extract_messages(record: dict[str, Any]) -> tuple[str, str, str] | None:
    """Return (system, user, assistant) strings from ChatML `messages` or flat shorthand."""
    messages = record.get("messages")
    if isinstance(messages, list):
        by_role: dict[str, str] = {}
        for msg in messages:
            if isinstance(msg, dict) and isinstance(msg.get("role"), str) and isinstance(msg.get("content"), str):
                by_role[msg["role"]] = msg["content"]
        if "user" in by_role and "assistant" in by_role:
            return by_role.get("system", ""), by_role["user"], by_role["assistant"]
        return None
    if isinstance(record.get("user"), str) and isinstance(record.get("assistant"), str):
        system = record.get("system", "")
        return system if isinstance(system, str) else "", record["user"], record["assistant"]
    return None


def _check_strict_assistant_json(assistant_content: str) -> bool:
    stripped = _CODE_FENCE_RE.sub("", assistant_content.strip()).strip()
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return False
    return isinstance(parsed, dict) and isinstance(parsed.get("lines"), list)


def validate_record(
    record: dict[str, Any],
    line_number: int = 1,
    config: ValidatorConfig | None = None,
) -> RecordResult:
    """Validate one parsed JSONL training record against all Subloc v3 invariants."""
    cfg = config or ValidatorConfig()
    issues: list[ValidationIssue] = []

    extracted = _extract_messages(record)
    if extracted is None:
        issues.append(
            ValidationIssue(
                "invalid_record_structure",
                "Record must contain `messages` with user/assistant roles (or flat `user`/`assistant` strings).",
            )
        )
        return RecordResult(line_number=line_number, valid=False, cue_count=0, tgt_code=None, issues=issues)

    system_content, user_content, assistant_content = extracted
    tgt_code = infer_tgt_code(record, system_content)

    # 1. Input prompt checks (Subloc v3 cues, no stale max_chars).
    input_cues = extract_input_cues(user_content)
    if not input_cues:
        issues.append(ValidationIssue("no_input_cues", "No valid JSON cue objects found in user prompt."))
        return RecordResult(line_number=line_number, valid=False, cue_count=0, tgt_code=tgt_code, issues=issues)

    for cue in input_cues:
        if "max_chars" in cue:
            issues.append(
                ValidationIssue(
                    "stale_max_chars_field",
                    "Input cue contains deprecated `max_chars` field (removed in Subloc v3).",
                    cue_id=cue["id"],
                )
            )

    expected_ids = [int(c["id"]) for c in input_cues]
    input_by_id: dict[int, dict[str, Any]] = {int(c["id"]): c for c in input_cues}
    if len(input_by_id) != len(expected_ids):
        issues.append(ValidationIssue("duplicate_input_ids", "User prompt contains duplicate cue IDs."))

    # 2. Assistant envelope checks (no Gemma 4 thinking blocks, strict JSON structure).
    if "<|channel>thought" in assistant_content or "<channel|>" in assistant_content:
        issues.append(
            ValidationIssue(
                "thinking_block_leak",
                (
                    "Assistant output contains `<|channel>thought` / `<channel|>` tags; "
                    "Subloc uses reasoning_effort='none'."
                ),
            )
        )

    if not _check_strict_assistant_json(assistant_content):
        issues.append(
            ValidationIssue(
                "malformed_json",
                'Assistant output is not strict JSON matching `{"lines": [...]}`.',
            )
        )

    parsed_items = _items(assistant_content)
    returned_ids = [cue_id for cue_id, _, _ in parsed_items]
    id_counts = Counter(returned_ids)

    # 3. ID completeness, duplicates, extras, and ordering.
    missing_ids = [i for i in expected_ids if i not in id_counts]
    extra_ids = [i for i in returned_ids if i not in input_by_id]
    duplicate_ids = sorted(i for i, count in id_counts.items() if count > 1)

    for i in missing_ids:
        issues.append(ValidationIssue("missing_id", f"Missing output item for cue id {i}.", cue_id=i))
    for i in extra_ids:
        issues.append(ValidationIssue("extra_id", f"Unexpected output item for unknown cue id {i}.", cue_id=i))
    for i in duplicate_ids:
        issues.append(
            ValidationIssue("duplicate_id", f"Duplicate output item for cue id {i} ({id_counts[i]}x).", cue_id=i)
        )
    if not missing_ids and not extra_ids and not duplicate_ids and returned_ids != expected_ids:
        issues.append(ValidationIssue("order_mismatch", "Output cue IDs are not in the same order as input cues."))

    # 4. Optional `to` addressee checks when voices or pre-given listeners are active.
    expects_to = (
        any("speaker" in c or "to" in c for c in input_cues)
        or 'in "to"' in user_content
        or 'put that in "to"' in system_content
    )
    targets = _targets(assistant_content) if expects_to else {}
    if expects_to:
        for cue in input_cues:
            cid = int(cue["id"])
            got_to = targets.get(cid)
            if not got_to:
                issues.append(ValidationIssue("missing_to", f'Missing `"to"` field for cue id {cid}.', cue_id=cid))
                continue
            speaker = cue.get("speaker")
            if isinstance(speaker, str) and got_to == speaker:
                issues.append(
                    ValidationIssue(
                        "self_addressed_to",
                        f'Cue id {cid} sets `"to"` equal to its own speaker ({speaker}).',
                        cue_id=cid,
                    )
                )
            given_to = cue.get("to")
            if isinstance(given_to, str) and got_to != given_to:
                issues.append(
                    ValidationIssue(
                        "given_to_mismatch",
                        f'Cue id {cid} changed pre-given `"to"` ({given_to!r} -> {got_to!r}).',
                        cue_id=cid,
                    )
                )

    # 5. Per-item anchoring, Arabic cleanliness, and truncation/expansion checks.
    check_anchor = len(expected_ids) > 1
    seen_ids: set[int] = set()
    for cue_id, src_echo, tgt_text in parsed_items:
        if cue_id not in input_by_id or cue_id in seen_ids:
            continue
        seen_ids.add(cue_id)
        src_text = str(input_by_id[cue_id]["text"])

        if not tgt_text.strip():
            issues.append(
                ValidationIssue("empty_translation", f"Empty translation for cue id {cue_id}.", cue_id=cue_id)
            )
            continue

        if check_anchor:
            if cfg.require_src_echo and not src_echo.strip():
                issues.append(
                    ValidationIssue("empty_src_echo", f'Empty `"src"` anchor echo for cue id {cue_id}.', cue_id=cue_id)
                )
            elif src_echo.strip() and not anchored(src_echo, src_text):
                issues.append(
                    ValidationIssue(
                        "unanchored_src",
                        f'Unanchored `"src"` echo ({src_echo!r}) does not match input text for cue id {cue_id}.',
                        cue_id=cue_id,
                    )
                )

        if tgt_code == "ar":
            persian = find_persian_chars(tgt_text)
            if persian:
                issues.append(
                    ValidationIssue(
                        "persian_letter_leak",
                        f"Persian/Urdu letters {persian} found in Arabic output for cue id {cue_id}.",
                        cue_id=cue_id,
                    )
                )
            latin_leaks = find_latin_leaks(tgt_text)
            if latin_leaks:
                issues.append(
                    ValidationIssue(
                        "latin_word_leak",
                        f"Disallowed Latin word(s) {latin_leaks} in Arabic output for cue id {cue_id}.",
                        cue_id=cue_id,
                    )
                )

        src_clean = src_text.strip()
        tgt_clean = tgt_text.strip()
        if _is_cjk_dense(src_clean):
            min_chars, min_ratio, max_ratio = cfg.cjk_min_src_chars, cfg.cjk_min_ratio, cfg.cjk_max_ratio
        else:
            min_chars, min_ratio, max_ratio = cfg.min_src_chars, cfg.min_ratio, cfg.max_ratio

        if len(src_clean) >= min_chars:
            ratio = len(tgt_clean) / len(src_clean)
            if ratio < min_ratio:
                issues.append(
                    ValidationIssue(
                        "suspicious_truncation",
                        (
                            f"Suspiciously short translation for cue id {cue_id} "
                            f"(len ratio {ratio:.2f} < {min_ratio:.2f})."
                        ),
                        cue_id=cue_id,
                    )
                )
            elif ratio > max_ratio:
                issues.append(
                    ValidationIssue(
                        "suspicious_expansion",
                        f"Suspiciously long translation for cue id {cue_id} (len ratio {ratio:.2f} > {max_ratio:.2f}).",
                        cue_id=cue_id,
                    )
                )

    return RecordResult(
        line_number=line_number,
        valid=not issues,
        cue_count=len(expected_ids),
        tgt_code=tgt_code,
        issues=issues,
    )


def validate_jsonl_file(
    path: Path,
    *,
    config: ValidatorConfig | None = None,
    max_sample_failures: int = 20,
    write_clean: Path | None = None,
    write_rejected: Path | None = None,
) -> ValidationSummary:
    """Validate an entire `.jsonl` file and optionally split clean vs rejected records."""
    cfg = config or ValidatorConfig()
    total_records = 0
    valid_records = 0
    total_cues = 0
    issue_counts: Counter[str] = Counter()
    sample_failures: list[dict[str, Any]] = []

    clean_fh = write_clean.open("w", encoding="utf-8", newline="\n") if write_clean else None
    rejected_fh = write_rejected.open("w", encoding="utf-8", newline="\n") if write_rejected else None

    try:
        with path.open("r", encoding="utf-8") as fh:
            for line_number, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                total_records += 1
                try:
                    record = json.loads(stripped)
                except ValueError as exc:
                    result = RecordResult(
                        line_number=line_number,
                        valid=False,
                        cue_count=0,
                        tgt_code=None,
                        issues=[ValidationIssue("invalid_jsonl_line", f"JSON parse error: {exc}")],
                    )
                else:
                    if not isinstance(record, dict):
                        result = RecordResult(
                            line_number=line_number,
                            valid=False,
                            cue_count=0,
                            tgt_code=None,
                            issues=[ValidationIssue("invalid_jsonl_line", "JSONL line must decode to a JSON object.")],
                        )
                    else:
                        result = validate_record(record, line_number=line_number, config=cfg)

                total_cues += result.cue_count
                if result.valid:
                    valid_records += 1
                    if clean_fh is not None:
                        clean_fh.write(stripped + "\n")
                else:
                    for issue in result.issues:
                        issue_counts[issue.code] += 1
                    if len(sample_failures) < max_sample_failures:
                        sample_failures.append(
                            {
                                "line_number": result.line_number,
                                "tgt_code": result.tgt_code,
                                "issues": [asdict(i) for i in result.issues],
                            }
                        )
                    if rejected_fh is not None:
                        rejected_fh.write(stripped + "\n")
    finally:
        if clean_fh is not None:
            clean_fh.close()
        if rejected_fh is not None:
            rejected_fh.close()

    invalid_records = total_records - valid_records
    pass_rate = (valid_records / total_records * 100.0) if total_records else 100.0
    return ValidationSummary(
        path=str(path),
        total_records=total_records,
        valid_records=valid_records,
        invalid_records=invalid_records,
        total_cues=total_cues,
        pass_rate=round(pass_rate, 2),
        issue_counts=dict(sorted(issue_counts.items())),
        sample_failures=sample_failures,
    )


def format_text_report(summary: ValidationSummary) -> str:
    """Format a human-readable summary report."""
    lines = [
        f"Subloc Training JSONL Validation Report: {summary.path}",
        f"  Records : {summary.valid_records}/{summary.total_records} valid ({summary.pass_rate:.2f}%), "
        f"{summary.invalid_records} invalid",
        f"  Cues    : {summary.total_cues}",
    ]
    if summary.issue_counts:
        lines.append("  Issues by code:")
        for code, count in summary.issue_counts.items():
            lines.append(f"    - {code}: {count}")
    if summary.sample_failures:
        lines.append(f"  Sample failures (first {len(summary.sample_failures)}):")
        for fail in summary.sample_failures:
            codes = ", ".join(i["code"] for i in fail["issues"])
            lines.append(f"    line {fail['line_number']}: {codes}")
            for issue in fail["issues"][:3]:
                lines.append(f"      * {issue['message']}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a Subloc JSONL training/distillation file against Subloc v3 invariants."
    )
    parser.add_argument("jsonl_path", type=Path, help="Path to the .jsonl dataset file to validate.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON report.")
    parser.add_argument("--min-ratio", type=float, default=0.30, help="Min tgt/src length ratio for non-CJK lines.")
    parser.add_argument("--max-ratio", type=float, default=3.00, help="Max tgt/src length ratio for non-CJK lines.")
    parser.add_argument("--cjk-min-ratio", type=float, default=0.70, help="Min tgt/src length ratio for CJK lines.")
    parser.add_argument("--cjk-max-ratio", type=float, default=6.50, help="Max tgt/src length ratio for CJK lines.")
    parser.add_argument("--max-samples", type=int, default=20, help="Maximum failing records shown in report.")
    parser.add_argument("--write-clean", type=Path, default=None, help="Optional path to write valid JSONL records.")
    parser.add_argument(
        "--write-rejected", type=Path, default=None, help="Optional path to write invalid JSONL records."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.jsonl_path.is_file():
        print(f"Error: file not found: {args.jsonl_path}", file=sys.stderr)
        return 2

    cfg = ValidatorConfig(
        min_ratio=args.min_ratio,
        max_ratio=args.max_ratio,
        cjk_min_ratio=args.cjk_min_ratio,
        cjk_max_ratio=args.cjk_max_ratio,
    )
    summary = validate_jsonl_file(
        args.jsonl_path,
        config=cfg,
        max_sample_failures=args.max_samples,
        write_clean=args.write_clean,
        write_rejected=args.write_rejected,
    )
    if args.as_json:
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    else:
        print(format_text_report(summary))
    return 0 if summary.invalid_records == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
