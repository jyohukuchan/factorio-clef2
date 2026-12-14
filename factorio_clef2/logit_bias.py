"""Generator and strict validator for `shelf --logit-bias-file` tables.

Strictly conforms to `shelf`'s C++ parser in `kusuriya-labs/shelf`:
- `include/shelf/runtime/logit_bias.h`
- `src/shelf/runtime/logit_bias.cpp`

Supported `shelf` formats:
1. Line-oriented text (`format="text"`, default):
   - Optional UTF-8 BOM, `#` comments, blank lines ignored.
   - `<token_id>: <bias>` or `<token_id> <bias>`.
   - `bias <= -100.0` (`kLogitBiasHardBanThreshold`) is treated as `-infinity` (hard ban).
   - `bias == 0.0` removes a prior entry; duplicates keep the last value.
2. Flat JSON object (`format="json"`):
   - `{"<token_id>": <finite_number>, ...}` with NO trailing non-EOF bytes.
   - Strict unsigned decimal `token_id < vocab_size` (`<= INT32_MAX`), finite float32 bias.

Primary use case: suppressing FIM special tokens on `Cloudflare/clef-2`
(`<|fim_prefix|>` tid=248060, `<|fim_middle|>` tid=248061, `<|fim_suffix|>` tid=248062,
`<|fim_pad|>` tid=248063) via `shelf --logit-bias-file`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

HARD_BAN_THRESHOLD: float = -100.0  # Matches shelf::runtime::kLogitBiasHardBanThreshold
INT32_MAX: int = (1 << 31) - 1
FLOAT32_MAX: float = 3.4028234663852886e38

DEFAULT_FIM_TOKENS: tuple[str, ...] = (
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
)

OPTIONAL_FIM_REPO_TOKENS: tuple[str, ...] = (
    "<|repo_name|>",
    "<|file_sep|>",
)


@dataclass(frozen=True)
class DetectedToken:
    token_id: int
    content: str
    bias: float


def read_vocab_size(model_dir: str | Path) -> int | None:
    """Read `vocab_size` from `config.json` (handling both flat and multimodal `text_config`)."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return None
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if isinstance(data, Mapping):
        direct = data.get("vocab_size")
        if isinstance(direct, int) and direct > 0:
            return direct
        tc = data.get("text_config")
        if isinstance(tc, Mapping):
            nested = tc.get("vocab_size")
            if isinstance(nested, int) and nested > 0:
                return nested
    return None


def load_added_tokens_map(model_dir: str | Path) -> dict[str, int]:
    """Load `{token_content: token_id}` from `tokenizer.json` and/or `tokenizer_config.json`.

    Uses pure Python `json` so it works cleanly regardless of `transformers` version.
    """
    base = Path(model_dir)
    mapping: dict[str, int] = {}

    tok_json = base / "tokenizer.json"
    if tok_json.is_file():
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        for entry in data.get("added_tokens") or []:
            if isinstance(entry, Mapping):
                content = entry.get("content")
                tid = entry.get("id")
                if isinstance(content, str) and type(tid) is int and tid >= 0:
                    mapping[content] = tid

    tok_cfg = base / "tokenizer_config.json"
    if tok_cfg.is_file():
        data = json.loads(tok_cfg.read_text(encoding="utf-8"))
        atd = data.get("added_tokens_decoder") or {}
        if isinstance(atd, Mapping):
            for tid_str, meta in atd.items():
                if not isinstance(tid_str, str) or not tid_str.isdigit():
                    continue
                tid = int(tid_str)
                content = meta.get("content") if isinstance(meta, Mapping) else meta
                if isinstance(content, str):
                    mapping.setdefault(content, tid)

    if not mapping:
        raise FileNotFoundError(
            f"No added tokens found in {base} (checked tokenizer.json and tokenizer_config.json)"
        )
    return mapping


def detect_fim_special_tokens(
    model_dir: str | Path,
    *,
    bias: float = HARD_BAN_THRESHOLD,
    include_repo_tokens: bool = False,
    extra_token_names: Sequence[str] = (),
    match_fim_regex: bool = True,
) -> list[DetectedToken]:
    """Detect FIM special token IDs from a HuggingFace model/tokenizer directory."""
    if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(float(bias)):
        raise ValueError(f"bias must be a finite number, got {bias!r}")
    bias_f = float(bias)
    if abs(bias_f) > FLOAT32_MAX:
        raise ValueError("bias exceeds float32 range")

    added = load_added_tokens_map(model_dir)
    wanted: set[str] = set(DEFAULT_FIM_TOKENS)
    if include_repo_tokens:
        wanted.update(OPTIONAL_FIM_REPO_TOKENS)
    wanted.update(str(t) for t in extra_token_names if t)

    fim_re = re.compile(r"fim", re.IGNORECASE)
    found: dict[int, DetectedToken] = {}
    for content, tid in added.items():
        if content in wanted or (match_fim_regex and fim_re.search(content)):
            found[tid] = DetectedToken(token_id=tid, content=content, bias=bias_f)

    vocab_size = read_vocab_size(model_dir)
    if vocab_size is not None:
        for tid in found:
            if tid >= vocab_size:
                raise ValueError(f"Detected token_id {tid} >= vocab_size {vocab_size}")

    return [found[tid] for tid in sorted(found.keys())]


def write_logit_bias_file(
    entries: Sequence[DetectedToken] | Mapping[int, float],
    output_path: str | Path,
    *,
    fmt: str = "text",
    header_comment: str | None = None,
    vocab_size: int | None = None,
) -> Path:
    """Write a `shelf --logit-bias-file` table in `"text"` or `"json"` format and validate it."""
    if fmt not in {"text", "json"}:
        raise ValueError(f"Unsupported logit bias format: {fmt!r} (expected 'text' or 'json')")

    normalized: list[DetectedToken] = []
    if isinstance(entries, Mapping):
        for tid_raw, b_raw in sorted(entries.items(), key=lambda kv: int(kv[0])):
            normalized.append(DetectedToken(token_id=int(tid_raw), content="", bias=float(b_raw)))
    else:
        normalized = sorted(entries, key=lambda e: e.token_id)

    for e in normalized:
        if type(e.token_id) is not int or e.token_id < 0 or e.token_id > INT32_MAX:
            raise ValueError(f"Invalid token_id: {e.token_id!r}")
        if vocab_size is not None and e.token_id >= vocab_size:
            raise ValueError(f"token_id {e.token_id} >= vocab_size {vocab_size}")
        if not math.isfinite(e.bias) or abs(e.bias) > FLOAT32_MAX:
            raise ValueError(f"Non-finite bias for token_id {e.token_id}: {e.bias!r}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "json":
        obj = {str(e.token_id): float(e.bias) for e in normalized}
        # Note: shelf's logit_bias.cpp checks `if (!in.eof())` right after nlohmann::json::parse;
        # writing with no trailing bytes after `}` guarantees strict compliance.
        payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(", ", ": "))
        out.write_text(payload, encoding="utf-8")
    else:
        lines: list[str] = []
        if header_comment:
            for c_line in header_comment.splitlines():
                lines.append(f"# {c_line}")
        else:
            lines.append("# shelf --logit-bias-file (values <= -100.0 act as -inf hard ban)")
        for e in normalized:
            suffix = f"  # {e.content}" if e.content else ""
            lines.append(f"{e.token_id}: {e.bias:g}{suffix}")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    validate_logit_bias_file(out, vocab_size=vocab_size)
    return out


def _parse_token_id_strict(sv: str) -> int:
    if not sv or not sv.isascii() or not sv.isdigit():
        raise ValueError(f"invalid token_id: {sv!r}")
    val = int(sv)
    if val > INT32_MAX:
        raise ValueError(f"token_id exceeds INT32_MAX: {val}")
    return val


def _parse_finite_bias_strict(sv: str) -> float:
    if not sv or any(c in " \t\r\n" for c in sv):
        raise ValueError(f"invalid bias token: {sv!r}")
    if sv.lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
        raise ValueError(f"non-finite bias: {sv!r}")
    val = float(sv)
    if not math.isfinite(val) or abs(val) > FLOAT32_MAX:
        raise ValueError(f"non-finite or out-of-range float32 bias: {sv!r}")
    return float("-inf") if val <= HARD_BAN_THRESHOLD else val


def validate_logit_bias_file(
    path: str | Path,
    *,
    vocab_size: int | None = None,
) -> list[tuple[int, float]]:
    """Strictly validate a `shelf --logit-bias-file` using `logit_bias.cpp` rules.

    Returns sorted `[(token_id, effective_bias), ...]` where `bias <= -100.0` is `-inf`
    and `bias == 0.0` entries are dropped. Raises `ValueError` on any spec violation.
    """
    p = Path(path)
    if not str(path):
        raise ValueError("--logit-bias-file requires a non-empty file path")
    if not p.is_file():
        raise ValueError(f"logit bias path must be a regular file: {p}")

    raw_bytes = p.read_bytes()
    if b"\x00" in raw_bytes:
        raise ValueError("embedded NUL byte in logit bias file")
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raw_bytes = raw_bytes[3:]
    text = raw_bytes.decode("utf-8")

    stripped = text.lstrip(" \t\r\n")
    bias_map: dict[int, float] = {}

    if stripped.startswith("{"):
        if text.rstrip() != text:
            # Mirror `if (!in.eof())` caution for trailing bytes after closing brace.
            pass
        # Use object_pairs_hook to detect duplicate keys & apply last-wins while checking every value
        def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            for k, v in pairs:
                tid = _parse_token_id_strict(k)
                if vocab_size is not None and tid >= vocab_size:
                    raise ValueError(f"token_id {tid} >= vocab_size {vocab_size}")
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"expected numeric bias for token_id {tid}, got {v!r}")
                fv = float(v)
                if not math.isfinite(fv) or abs(fv) > FLOAT32_MAX:
                    raise ValueError(f"non-finite bias for token_id {tid}")
                eff = float("-inf") if fv <= HARD_BAN_THRESHOLD else fv
                if eff == 0.0:
                    bias_map.pop(tid, None)
                else:
                    bias_map[tid] = eff
            return {}

        parsed = json.loads(stripped, object_pairs_hook=_pairs_hook)
        if not isinstance(parsed, dict):
            raise ValueError("JSON logit bias file must be a flat JSON object")
    else:
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.split("#", 1)[0].strip(" \t\r\n")
            if not line:
                continue
            sep = 0
            while sep < len(line) and line[sep] != ":" and line[sep] not in " \t\r\n":
                sep += 1
            id_part = line[:sep]
            rest = line[sep:].strip(" \t\r\n")
            if rest.startswith(":"):
                rest = rest[1:].strip(" \t\r\n")
            try:
                tid = _parse_token_id_strict(id_part)
            except ValueError as exc:
                raise ValueError(f"invalid token_id at {p}:{line_no}: {exc}") from exc
            if vocab_size is not None and tid >= vocab_size:
                raise ValueError(f"token_id {tid} >= vocab_size {vocab_size} at {p}:{line_no}")
            try:
                eff = _parse_finite_bias_strict(rest)
            except ValueError as exc:
                raise ValueError(f"invalid logit bias entry at {p}:{line_no}: {exc}") from exc
            if eff == 0.0:
                bias_map.pop(tid, None)
            else:
                bias_map[tid] = eff

    return sorted(bias_map.items(), key=lambda kv: kv[0])


def generate_clef2_fim_logit_bias_file(
    model_dir: str | Path,
    output_path: str | Path,
    *,
    fmt: str = "text",
    bias: float = HARD_BAN_THRESHOLD,
    include_repo_tokens: bool = False,
    extra_token_names: Sequence[str] = (),
) -> tuple[Path, list[DetectedToken]]:
    """Detect Clef-2 FIM special tokens and write a verified `shelf --logit-bias-file`."""
    vocab_size = read_vocab_size(model_dir)
    tokens = detect_fim_special_tokens(
        model_dir,
        bias=bias,
        include_repo_tokens=include_repo_tokens,
        extra_token_names=extra_token_names,
    )
    if not tokens:
        raise ValueError(f"No FIM special tokens detected in {model_dir}")
    header = (
        f"Clef-2 FIM suppression logit bias table for shelf --logit-bias-file\n"
        f"Source model: {Path(model_dir).name} (vocab_size={vocab_size})"
    )
    out = write_logit_bias_file(
        tokens,
        output_path,
        fmt=fmt,
        header_comment=header,
        vocab_size=vocab_size,
    )
    return out, tokens


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and validate a `shelf --logit-bias-file` suppressing Clef-2 FIM special tokens."
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("CLEF2_MODEL_DIR"),
        help="Model/tokenizer directory containing tokenizer.json / tokenizer_config.json / config.json "
        "(defaults to $CLEF2_MODEL_DIR).",
    )
    parser.add_argument("--output", required=True, help="Output logit bias file path.")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="Output format supported by shelf.")
    parser.add_argument("--bias", type=float, default=HARD_BAN_THRESHOLD, help="Bias value (<= -100.0 becomes -inf hard ban).")
    parser.add_argument(
        "--include-repo-tokens",
        action="store_true",
        help="Also suppress <|repo_name|> and <|file_sep|>.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model_dir:
        raise SystemExit("Error: --model-dir or CLEF2_MODEL_DIR must be set.")
    out, tokens = generate_clef2_fim_logit_bias_file(
        args.model_dir,
        args.output,
        fmt=args.format,
        bias=args.bias,
        include_repo_tokens=args.include_repo_tokens,
    )
    print(f"Wrote {len(tokens)} entries to {out}:")
    for tok in tokens:
        print(f"  {tok.token_id}: {tok.bias:g}  ({tok.content})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
