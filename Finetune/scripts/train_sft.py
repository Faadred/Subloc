"""Subloc-Gemma4-E4B BF16 LoRA SFT training script (Unsloth + TRL).

Driven by `Finetune/configs/sft_gemma4_e4b.yaml`.

Key invariants:
- Prefers the pre-SFT Heretic checkpoint (`Finetune/models/gemma-4-E4B-it-heretic`)
  when present locally; otherwise falls back to `unsloth/gemma-4-E4B-it`
  (or explicit `--base-model`).
- Strictly uses Gemma 4 non-thinking chat template (`chat_template="gemma-4"`,
  NEVER `"gemma-4-thinking"`), rejecting any `<|channel>thought` blocks.
- Masks system/user prompt tokens with `train_on_responses_only` using
  `instruction_part="<|turn>user\\n"` and `response_part="<|turn>model\\n"`.
- Runs a **mandatory masking sanity check BEFORE step 1** on `train_dataset[0]`,
  asserting assistant JSON tokens are unmasked (`label != -100`) and prompt
  tokens are masked (`label == -100`).
- Saves both the LoRA adapter and merged BF16 safetensors
  (`save_pretrained_merged(..., save_method="merged_16bit")`).
- `--dry-run` works cleanly without a GPU, PyTorch, or Unsloth installed.

Usage:
    # Smoke test config/paths/data (works on Windows or CI without GPU):
    python Finetune/scripts/train_sft.py --dry-run

    # Full WSL2 training run:
    python Finetune/scripts/train_sft.py
    python Finetune/scripts/train_sft.py --config Finetune/configs/sft_gemma4_e4b.yaml \\
        --train Finetune/data/processed/train_sft.jsonl \\
        --eval Finetune/data/eval/val_sft.jsonl
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "Finetune" / "configs" / "sft_gemma4_e4b.yaml"
DEFAULT_MERGED_DIR = "Finetune/outputs/sft_merged_bf16"

EXPECTED_TEMPLATE = "gemma-4"
EXPECTED_INSTRUCTION_PART = "<|turn>user\n"
EXPECTED_RESPONSE_PART = "<|turn>model\n"
THINKING_MARKERS = ("<|channel>thought", "<channel|>")


def resolve_repo_path(path_str: str) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    path = Path(path_str)
    return path if path.is_absolute() else (REPO_ROOT / path)


def has_safetensors(directory: Path) -> bool:
    """Return True if `directory` contains at least one `.safetensors` file."""
    return directory.is_dir() and any(directory.glob("*.safetensors"))


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate the YAML training config."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a YAML mapping: {config_path}")
    validate_config(raw)
    return raw


def validate_config(cfg: dict[str, Any]) -> None:
    """Assert required YAML sections/keys and Subloc Gemma 4 non-thinking invariants."""
    required_sections = ("run", "model", "chat_template", "lora", "data", "sft", "export")
    missing = [s for s in required_sections if not isinstance(cfg.get(s), dict)]
    if missing:
        raise ValueError(f"Config is missing required section(s): {missing}")

    tmpl = cfg["chat_template"]
    tmpl_name = tmpl.get("name")
    if tmpl_name != EXPECTED_TEMPLATE:
        raise ValueError(
            f"chat_template.name must be {EXPECTED_TEMPLATE!r} (got {tmpl_name!r}). "
            "Subloc sends reasoning_effort='none'; never use 'gemma-4-thinking'."
        )
    if not tmpl.get("train_on_responses_only", True):
        raise ValueError("chat_template.train_on_responses_only must be true for Subloc SFT.")
    if tmpl.get("instruction_part") != EXPECTED_INSTRUCTION_PART:
        raise ValueError(
            f"chat_template.instruction_part must be {EXPECTED_INSTRUCTION_PART!r} "
            f"(got {tmpl.get('instruction_part')!r})."
        )
    if tmpl.get("response_part") != EXPECTED_RESPONSE_PART:
        raise ValueError(
            f"chat_template.response_part must be {EXPECTED_RESPONSE_PART!r} (got {tmpl.get('response_part')!r})."
        )

    if cfg["data"].get("packing", False):
        raise ValueError("data.packing must be false when using strict per-batch response masking.")

    target_modules = cfg["lora"].get("target_modules")
    if not isinstance(target_modules, list) or not target_modules:
        raise ValueError("lora.target_modules must be a non-empty list.")


def _looks_like_local_path(model_ref: str) -> bool:
    path = Path(model_ref)
    if path.is_absolute():
        return True
    if model_ref.startswith((".", "Finetune/", "Finetune\\", "models/", "models\\", "outputs/", "outputs\\")):
        return True
    return resolve_repo_path(model_ref).exists()


def resolve_base_model(cfg: dict[str, Any], override: str | None = None) -> tuple[str, str]:
    """Return `(model_id_or_path, reason)` preferring local Heretic weights if available."""
    if override:
        override_path = resolve_repo_path(override)
        if override_path.exists():
            return str(override_path), "explicit --base-model local path"
        return override, "explicit --base-model"

    configured = str(cfg["model"].get("base_model", "")).strip()
    fallback = str(cfg["model"].get("fallback_base_model", "unsloth/gemma-4-E4B-it")).strip()

    if configured and _looks_like_local_path(configured):
        local_dir = resolve_repo_path(configured)
        if has_safetensors(local_dir):
            return str(local_dir), "detected pre-SFT Heretic checkpoint"
        return fallback, f"local base_model not found ({configured}); falling back"

    if configured:
        return configured, "configured model ID"
    return fallback, "default fallback model ID"


def extract_messages(record: dict[str, Any], line_number: int) -> list[dict[str, str]]:
    """Extract normalized ChatML messages and reject Gemma 4 thinking-block leaks."""
    raw_messages = record.get("messages")
    if isinstance(raw_messages, list):
        messages: list[dict[str, str]] = []
        for msg in raw_messages:
            if not isinstance(msg, dict):
                raise ValueError(f"Line {line_number}: message entry must be an object.")
            role = msg.get("role")
            content = msg.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise ValueError(f"Line {line_number}: message must have string role/content.")
            messages.append({"role": role, "content": content})
    elif isinstance(record.get("user"), str) and isinstance(record.get("assistant"), str):
        messages = []
        if isinstance(record.get("system"), str) and record["system"]:
            messages.append({"role": "system", "content": record["system"]})
        messages.append({"role": "user", "content": record["user"]})
        messages.append({"role": "assistant", "content": record["assistant"]})
    else:
        raise ValueError(f"Line {line_number}: missing `messages` list (or flat `user`/`assistant`).")

    roles = {m["role"] for m in messages}
    if "user" not in roles or "assistant" not in roles:
        raise ValueError(f"Line {line_number}: record must include both 'user' and 'assistant' messages.")

    for msg in messages:
        if msg["role"] == "assistant":
            for marker in THINKING_MARKERS:
                if marker in msg["content"]:
                    raise ValueError(
                        f"Line {line_number}: assistant content contains forbidden thinking marker {marker!r}."
                    )
    return messages


def load_jsonl_messages(path: Path) -> list[list[dict[str, str]]]:
    """Read a JSONL dataset file into validated ChatML message lists."""
    rows: list[list[dict[str, str]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_number, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_number}: JSONL line must be a JSON object.")
            rows.append(extract_messages(obj, line_number))
    if not rows:
        raise ValueError(f"Dataset file is empty: {path}")
    return rows


def verify_sample_masking(tokenizer: Any, sample: dict[str, Any], *, label: str = "train_dataset[0]") -> None:
    """Print and assert response-only label masking on a tokenized training sample.

    Raises `RuntimeError` BEFORE training step 1 if:
    - no tokens are masked (`-100`) or no tokens are unmasked (`!= -100`),
    - assistant JSON markers (`"lines"` / `{` / `}`) are missing from unmasked tokens,
    - any `<|channel>thought` / `<channel|>` thinking marker appears in unmasked tokens,
    - system/user prompt text leaks into unmasked tokens.
    """
    raw_ids = sample.get("input_ids")
    raw_labels = sample.get("labels")
    if raw_ids is None or raw_labels is None:
        raise RuntimeError(f"{label} is missing 'input_ids' or 'labels'; cannot verify masking.")

    input_ids = raw_ids.tolist() if hasattr(raw_ids, "tolist") else list(raw_ids)
    labels = raw_labels.tolist() if hasattr(raw_labels, "tolist") else list(raw_labels)
    if len(input_ids) != len(labels):
        raise RuntimeError(f"{label}: input_ids ({len(input_ids)}) and labels ({len(labels)}) length mismatch.")

    masked_ids = [tok for tok, lbl in zip(input_ids, labels, strict=True) if lbl == -100]
    unmasked_ids = [tok for tok, lbl in zip(input_ids, labels, strict=True) if lbl != -100]

    if not masked_ids:
        raise RuntimeError(f"{label}: ZERO tokens masked (-100)! Prompt masking is broken.")
    if not unmasked_ids:
        raise RuntimeError(f"{label}: ZERO tokens unmasked (!= -100)! Assistant target is completely masked.")

    masked_text = str(tokenizer.decode(masked_ids, skip_special_tokens=False))
    unmasked_text = str(tokenizer.decode(unmasked_ids, skip_special_tokens=False))

    print("\n=== MANDATORY LABEL MASKING SANITY CHECK (sample 0) ===")
    print(f"Total tokens    : {len(input_ids)} (masked={len(masked_ids)}, unmasked={len(unmasked_ids)})")
    prompt_preview = masked_text[:320].replace("\n", "\\n")
    print(f"Masked prompt   : {prompt_preview}{'...' if len(masked_text) > 320 else ''}")
    target_preview = unmasked_text[:600].replace("\n", "\\n")
    print(f"Unmasked target : {target_preview}{'...' if len(unmasked_text) > 600 else ''}")
    print("=======================================================\n")

    if '"lines"' not in unmasked_text or "{" not in unmasked_text or "}" not in unmasked_text:
        raise RuntimeError(
            f'{label}: unmasked assistant tokens do NOT contain expected JSON (`"lines"` / `{{` / `}}`).'
        )
    for marker in THINKING_MARKERS:
        if marker in unmasked_text:
            raise RuntimeError(f"{label}: unmasked assistant tokens contain forbidden thinking marker {marker!r}.")

    prompt_leak_markers = (
        "<|turn>user",
        "You are a professional subtitle translator",
        "CONTEXT ONLY",
        "Translate every line below completely",
    )
    leaked = [m for m in prompt_leak_markers if m in unmasked_text]
    if leaked:
        raise RuntimeError(f"{label}: system/user prompt markers leaked into unmasked labels: {leaked}")

    if "<|turn>user" not in masked_text:
        raise RuntimeError(f"{label}: expected '<|turn>user' marker inside masked prompt tokens.")


def print_dry_run_summary(
    cfg: dict[str, Any],
    *,
    config_path: Path,
    base_model: str,
    base_reason: str,
    train_path: Path,
    eval_path: Path | None,
    output_dir: Path,
    merged_dir: Path,
) -> int:
    """Validate config & optional JSONL files without requiring GPU/Unsloth."""
    print("=== Subloc-Gemma4-E4B SFT Dry Run ===")
    print(f"Config       : {config_path}")
    print(f"Run name     : {cfg['run'].get('name')}")
    print(f"Base model   : {base_model} ({base_reason})")
    print(
        f"Template     : {cfg['chat_template']['name']} "
        f"(instruction={cfg['chat_template']['instruction_part']!r}, "
        f"response={cfg['chat_template']['response_part']!r})"
    )
    lora = cfg["lora"]
    print(
        f"LoRA         : r={lora['r']}, alpha={lora['lora_alpha']}, dropout={lora['lora_dropout']}, "
        f"load_in_4bit={cfg['model']['load_in_4bit']}, dtype={cfg['model']['dtype']}"
    )
    print(f"Targets      : {', '.join(lora['target_modules'])}")
    sft = cfg["sft"]
    eff_bs = int(sft["per_device_train_batch_size"]) * int(sft["gradient_accumulation_steps"])
    print(
        f"Schedule     : epochs={sft['num_train_epochs']}, eff_batch={eff_bs}, "
        f"lr={sft['learning_rate']}, optim={sft['optim']}, bf16={sft['bf16']}"
    )
    print(f"Output dir   : {output_dir}")
    print(f"Merged BF16  : {merged_dir}")
    print(f"Train file   : {train_path} ({'exists' if train_path.is_file() else 'NOT FOUND yet'})")
    if eval_path is not None:
        print(f"Eval file    : {eval_path} ({'exists' if eval_path.is_file() else 'NOT FOUND yet'})")

    if train_path.is_file():
        train_rows = load_jsonl_messages(train_path)
        print(f"Train check  : OK ({len(train_rows)} valid records, 0 thinking leaks)")
    else:
        print("Train check  : skipped (run prepare_sources.py + distill_local.py first)")

    if eval_path is not None and eval_path.is_file():
        eval_rows = load_jsonl_messages(eval_path)
        print(f"Eval check   : OK ({len(eval_rows)} valid records, 0 thinking leaks)")

    print("Dry run passed.")
    return 0


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str | None) -> Any:
    if not dtype_name or str(dtype_name).lower() == "auto":
        return None
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    key = str(dtype_name).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported model.dtype: {dtype_name!r}")
    return mapping[key]


def _filter_kwargs(callable_obj: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(callable_obj)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return candidate_kwargs
    return {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}


def run_training(
    cfg: dict[str, Any],
    *,
    base_model: str,
    base_reason: str,
    train_path: Path,
    eval_path: Path | None,
    output_dir: Path,
    merged_dir: Path,
) -> int:
    """Execute BF16 LoRA (or QLoRA) SFT with Unsloth + TRL and save merged BF16 weights."""
    if not train_path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")

    train_rows = load_jsonl_messages(train_path)
    eval_rows: list[list[dict[str, str]]] | None = None
    if eval_path is not None and eval_path.is_file():
        eval_rows = load_jsonl_messages(eval_path)

    # Lazy GPU/Unsloth imports so `--dry-run` works on Windows/CI without training deps.
    # Import `unsloth` FIRST so it patches `trl`, `transformers`, and `peft` cleanly.
    from unsloth import FastModel  # noqa: I001
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training (use --dry-run to validate config without a GPU).")

    model_cfg = cfg["model"]
    tmpl_cfg = cfg["chat_template"]
    lora_cfg = cfg["lora"]
    sft_cfg = cfg["sft"]
    run_cfg = cfg["run"]

    print(f"Loading base model: {base_model} ({base_reason})")
    print(f"VRAM device       : {torch.cuda.get_device_name(0)}")
    torch_dtype = _resolve_torch_dtype(torch, model_cfg.get("dtype"))
    max_seq_length = int(model_cfg["max_seq_length"])

    model, tokenizer = FastModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=torch_dtype,
        load_in_4bit=bool(model_cfg.get("load_in_4bit", False)),
        full_finetuning=False,
    )

    # Preserve the base checkpoint's official chat_template.jinja (supports llama-server --jinja
    # `reasoning_effort="none"` / `enable_thinking`) before Unsloth's `get_chat_template("gemma-4")`
    # swaps in its training-time template.
    original_chat_template_file: Path | None = None
    base_dir = Path(base_model)
    if base_dir.is_dir() and (base_dir / "chat_template.jinja").is_file():
        original_chat_template_file = base_dir / "chat_template.jinja"
    original_chat_template: str | None = getattr(tokenizer, "chat_template", None)

    tokenizer = get_chat_template(tokenizer, chat_template=str(tmpl_cfg["name"]))

    peft_kwargs = _filter_kwargs(
        FastModel.get_peft_model,
        {
            "finetune_vision_layers": False,
            "finetune_language_layers": True,
            "finetune_attention_modules": True,
            "finetune_mlp_modules": True,
            "r": int(lora_cfg["r"]),
            "lora_alpha": int(lora_cfg["lora_alpha"]),
            "lora_dropout": float(lora_cfg.get("lora_dropout", 0.0)),
            "bias": str(lora_cfg.get("bias", "none")),
            "random_state": int(run_cfg.get("seed", 42)),
            "use_gradient_checkpointing": lora_cfg.get("use_gradient_checkpointing", "unsloth"),
            "target_modules": list(lora_cfg["target_modules"]),
        },
    )
    model = FastModel.get_peft_model(model, **peft_kwargs)

    def render_rows(rows: list[list[dict[str, str]]]) -> Dataset:
        texts = [
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False) for messages in rows
        ]
        for idx, text in enumerate(texts):
            for marker in THINKING_MARKERS:
                if marker in text:
                    raise RuntimeError(
                        f"Rendered sample {idx} contains forbidden thinking marker {marker!r}; "
                        "check chat_template='gemma-4' settings."
                    )
        return Dataset.from_dict({"text": texts})

    train_dataset = render_rows(train_rows)
    eval_dataset = render_rows(eval_rows) if eval_rows is not None else None

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)
    lora_dir_str = run_cfg.get("lora_adapter_dir")
    lora_adapter_dir = resolve_repo_path(lora_dir_str) if lora_dir_str else (output_dir / "lora_adapter")

    per_device_bs = int(sft_cfg["per_device_train_batch_size"])
    grad_accum = int(sft_cfg["gradient_accumulation_steps"])
    epochs = float(sft_cfg["num_train_epochs"])
    total_steps = max(1, int((len(train_dataset) * epochs) // max(1, per_device_bs * grad_accum)))
    warmup_ratio = float(sft_cfg.get("warmup_ratio", 0.05))
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    sft_args_candidates: dict[str, Any] = {
        "output_dir": str(output_dir),
        "run_name": str(run_cfg.get("name", "subloc-gemma4-e4b")),
        "seed": int(run_cfg.get("seed", 42)),
        "dataset_text_field": "text",
        "max_length": max_seq_length,
        "max_seq_length": max_seq_length,
        "packing": bool(cfg["data"].get("packing", False)),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": per_device_bs,
        "per_device_eval_batch_size": int(sft_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": float(sft_cfg["learning_rate"]),
        "lr_scheduler_type": str(sft_cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": warmup_ratio,
        "warmup_steps": warmup_steps,
        "weight_decay": float(sft_cfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(sft_cfg.get("max_grad_norm", 1.0)),
        "optim": str(sft_cfg.get("optim", "adamw_8bit")),
        "bf16": bool(sft_cfg.get("bf16", True)),
        "fp16": bool(sft_cfg.get("fp16", False)),
        "logging_steps": int(run_cfg.get("logging_steps", 10)),
        "save_steps": int(run_cfg.get("save_steps", 200)),
        "save_total_limit": int(run_cfg.get("save_total_limit", 3)),
        "report_to": "none",
    }
    if eval_dataset is not None:
        sft_args_candidates["eval_strategy"] = "steps"
        sft_args_candidates["eval_steps"] = int(run_cfg.get("eval_steps", 100))

    sft_config_kwargs = _filter_kwargs(SFTConfig.__init__, sft_args_candidates)
    # Prefer warmup_ratio if supported; otherwise rely on computed warmup_steps.
    if "warmup_ratio" in sft_config_kwargs and "warmup_steps" in sft_config_kwargs:
        sft_config_kwargs.pop("warmup_steps", None)
    if "max_length" in sft_config_kwargs and "max_seq_length" in sft_config_kwargs:
        sft_config_kwargs.pop("max_seq_length", None)

    trainer_sig = inspect.signature(SFTTrainer.__init__)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "args": SFTConfig(**sft_config_kwargs),
    }
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer = train_on_responses_only(
        trainer,
        instruction_part=str(tmpl_cfg["instruction_part"]),
        response_part=str(tmpl_cfg["response_part"]),
    )

    # Mandatory sanity check BEFORE step 1.
    verify_sample_masking(tokenizer, trainer.train_dataset[0], label="train_dataset[0]")

    print("Starting SFT training (note: initial loss ~13-15 is normal on Gemma 4 E4B)...")
    train_result = trainer.train()
    metrics = dict(train_result.metrics) if getattr(train_result, "metrics", None) else {}

    print(f"Saving LoRA adapter -> {lora_adapter_dir}")
    lora_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_adapter_dir))
    tokenizer.save_pretrained(str(lora_adapter_dir))

    print(f"Saving merged BF16 safetensors -> {merged_dir}")
    model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

    # Restore official Gemma 4 chat_template.jinja in the merged export so `convert_hf_to_gguf.py`
    # embeds a template that honors `llama-server --jinja` `reasoning_effort="none"`.
    if original_chat_template_file is not None or original_chat_template:
        merged_jinja = merged_dir / "chat_template.jinja"
        if original_chat_template_file is not None:
            merged_jinja.write_text(original_chat_template_file.read_text(encoding="utf-8"), encoding="utf-8")
        elif original_chat_template:
            merged_jinja.write_text(str(original_chat_template), encoding="utf-8")
        tok_cfg_path = merged_dir / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            if isinstance(tok_cfg, dict) and "chat_template" in tok_cfg:
                tok_cfg.pop("chat_template", None)
                tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Restored official Gemma 4 chat_template.jinja -> {merged_jinja}")

    summary = {
        "run_name": run_cfg.get("name"),
        "base_model": base_model,
        "base_reason": base_reason,
        "train_records": len(train_rows),
        "eval_records": len(eval_rows) if eval_rows is not None else 0,
        "lora_adapter_dir": str(lora_adapter_dir),
        "merged_bf16_dir": str(merged_dir),
        "metrics": metrics,
    }
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved training summary -> {summary_path}")
    print("Next step: bash Finetune/scripts/export_gguf.sh")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Subloc-Gemma4-E4B with Unsloth + TRL BF16 LoRA SFT.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config path.")
    parser.add_argument("--train", type=Path, default=None, help="Override data.train_file.")
    parser.add_argument("--eval", dest="eval_file", type=Path, default=None, help="Override data.eval_file.")
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Override model.base_model (HF ID or local safetensors directory).",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Override run.output_dir.")
    parser.add_argument("--merged-dir", type=Path, default=None, help="Override export.merged_bf16_dir.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, base model resolution, and JSONL files without GPU/Unsloth.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config_path = args.config if args.config.is_absolute() else (REPO_ROOT / args.config)
    cfg = load_config(config_path)

    base_model, base_reason = resolve_base_model(cfg, args.base_model)
    train_path = args.train or resolve_repo_path(str(cfg["data"]["train_file"]))
    eval_cfg = cfg["data"].get("eval_file")
    eval_path = args.eval_file or (resolve_repo_path(str(eval_cfg)) if eval_cfg else None)
    output_dir = args.output_dir or resolve_repo_path(str(cfg["run"]["output_dir"]))
    merged_dir = args.merged_dir or resolve_repo_path(str(cfg["export"].get("merged_bf16_dir", DEFAULT_MERGED_DIR)))

    if args.dry_run:
        return print_dry_run_summary(
            cfg,
            config_path=config_path,
            base_model=base_model,
            base_reason=base_reason,
            train_path=train_path,
            eval_path=eval_path,
            output_dir=output_dir,
            merged_dir=merged_dir,
        )

    return run_training(
        cfg,
        base_model=base_model,
        base_reason=base_reason,
        train_path=train_path,
        eval_path=eval_path,
        output_dir=output_dir,
        merged_dir=merged_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
