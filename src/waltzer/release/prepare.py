"""Assemble the standalone Waltzer release from a compatible pretraining checkpoint."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
from model_tokenizer.tokenizer import Tokenizer
from tool_calling.config import Config, Loop
from tool_calling.model import LanguageModel

_RELEASE = Path(__file__).resolve().parent
_ROOT = _RELEASE.parents[2]
_DEFAULT_TOKENIZER = _ROOT / "trained-models/tokenizers/simple-wikipedia-comparison/8192.json"
_CHECKPOINT_FORMAT = "llm-from-scratch/tool-calling-pretrain"
_MODEL_SOURCE = _RELEASE.parent / "src/tool_calling"
_TOKENIZER_SOURCE = _ROOT / "libs/model-tokenizer/src/model_tokenizer"


def _model_config(settings: dict) -> Config:
    """Restore the shared loop and local window specs from the frozen JSON."""
    def block(spec):
        """Convert a local attention spec back to a tuple."""
        return tuple(spec) if isinstance(spec, list) else spec

    schedule = tuple(
        Loop(tuple(block(item) for item in spec["blocks"]), spec["passes"])
        if isinstance(spec, dict) else block(spec)
        for spec in settings["block_schedule"]
    )
    return Config(**(settings | {"block_schedule": schedule}))


def _validate_tokenizer(path: Path, release: dict) -> None:
    """Check the staged artifact's byte identity and model-facing IDs."""
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != release["tokenizer_sha256"]:
            raise ValueError("Tokenizer SHA-256 differs from the release config.")
    tokenizer = Tokenizer.load(path)
    if (tokenizer.vocab_size != release["vocab_size"]
            or tokenizer.control_token_ids.get("<END_OF_DOCUMENT>") != release["eod_token_id"]):
        raise ValueError("Tokenizer vocabulary or end-of-document ID differs from the release config.")


def _validate_checkpoint(checkpoint: dict, release: dict) -> None:
    """Bind the saved architecture and CPU FP32 tensors to the release config."""
    if not isinstance(checkpoint, dict) or checkpoint.get("kind") not in ("latest", "best"):
        raise ValueError("Expected a latest or best pretraining checkpoint.")
    metadata = checkpoint.get("metadata")
    if (not isinstance(metadata, dict) or metadata.get("format") != _CHECKPOINT_FORMAT
            or type(metadata.get("version")) is not int or metadata["version"] != 1):
        raise ValueError("Unsupported pretraining checkpoint format or version.")
    if (metadata.get("tokenizer_sha256") != release["tokenizer_sha256"]
            or metadata.get("vocab_size") != release["vocab_size"]):
        raise ValueError("Checkpoint tokenizer differs from the release config.")

    frozen = release["model_settings"]
    settings = metadata.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("Checkpoint model settings are missing.")
    for name, expected in frozen.items():
        # The trainer uses asdict(), which preserves the tuples in the block schedule.
        if name not in settings or json.dumps(settings[name], sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"Checkpoint setting {name} differs from the release config.")

    with torch.device("meta"):
        reference = LanguageModel(release["vocab_size"], _model_config(frozen))
    if sum(parameter.numel() for parameter in reference.parameters()) != release["parameter_count"]:
        raise ValueError("Canonical model parameter count differs from the release config.")

    weights = checkpoint.get("model")
    expected = reference.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys():
        raise ValueError("Checkpoint tensor keys differ from the canonical model.")
    for name, tensor in weights.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.device.type != "cpu" or tensor.dtype != torch.float32
                or tensor.shape != expected[name].shape):
            raise ValueError(f"Checkpoint tensor {name} must be a dense CPU FP32 tensor of shape {tuple(expected[name].shape)}.")


def _source_updates(metadata: dict, step: int) -> dict[str, int] | None:
    """Recover cumulative source updates from the saved data cursor."""
    mix = metadata.get("mix")
    start = metadata.get("mix_start_step")
    offsets = metadata.get("mix_offsets")
    if (not isinstance(mix, (tuple, list)) or not mix
            or any(not isinstance(source, str) or re.fullmatch(r"[a-z][a-z0-9_]*", source) is None for source in mix)
            or type(start) is not int or not 0 <= start <= step
            or not isinstance(offsets, dict) or offsets.keys() != set(mix)
            or any(type(count) is not int or count < 0 for count in offsets.values())
            or sum(offsets.values()) > start):
        return None
    cycles, tail = divmod(step - start, len(mix))
    prefix = Counter(mix[:tail])
    return {
        source: offsets[source] + cycles * count + prefix[source]
        for source, count in Counter(mix).items()
    }


def _checkpoint_notes(checkpoint: dict) -> str:
    """Describe only the stats attributable to the selected checkpoint."""
    kind = checkpoint["kind"]
    metadata = checkpoint["metadata"]
    if kind == "best":
        step = checkpoint.get("step")
        loss = checkpoint.get("validation_loss")
    else:
        progress = checkpoint.get("progress")
        if not isinstance(progress, dict):
            raise ValueError("Latest checkpoint progress is missing.")
        step = progress.get("step")
        loss = progress.get("best_loss") if progress.get("best_step") == step else None
    if type(step) is not int or step < 0:
        raise ValueError("Invalid completed update count in checkpoint.")
    batch = metadata["settings"].get("batch_size")
    if type(batch) is not int or batch < 1:
        raise ValueError("Invalid batch size in checkpoint.")
    context = metadata["settings"]["context_length"]

    lines = [
        "", "", "## Released checkpoint", "",
        f"- Checkpoint kind: `{kind}`",
        f"- Completed optimizer updates: {step:,}",
        f"- Nominal next-token targets: {step * batch * context:,} ({batch} × {context} per update)",
    ]
    if type(loss) in (int, float) and isfinite(loss):
        lines.append(f"- Weighted next-token validation loss: {loss}")
    updates = _source_updates(metadata, step) if step else None
    if updates is not None:
        lines.extend([
            "", "Cumulative sampling by completed optimizer update:", "",
            "| Source | Updates | Share |", "| --- | ---: | ---: |",
        ])
        for source, count in updates.items():
            lines.append(f"| `{source}` | {count:,} | {count / step:.2%} |")
        # The checkpoint's offsets can exclude updates from retired sources.
        other = step - sum(updates.values())
        if other:
            lines.append(f"| Other historical updates (not itemized) | {other:,} | {other / step:.2%} |")
    return "\n".join(lines) + "\n"


def _require_new_output(output: Path) -> None:
    """Refuse to replace an earlier staging directory."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")


def _prepare(checkpoint_path: Path, tokenizer: Path, output: Path, *, include_weights: bool,
             int8: bool, fp16: bool) -> None:
    """Publish complete output only after validation and optional weight export."""
    _require_new_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir()
        for name in ("README.md", "config.json", "generate.py", "quantization.py", "validation-loss.svg"):
            copyfile(_RELEASE / name, staging / name)
        release = json.loads((staging / "config.json").read_text(encoding="utf-8"))
        staged_tokenizer = staging / "tokenizer.json"
        copyfile(tokenizer, staged_tokenizer)
        _validate_tokenizer(staged_tokenizer, release)

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        _validate_checkpoint(checkpoint, release)
        for directory, description, source, modules in (
            ("waltzer", "Waltzer model and inference settings.", _MODEL_SOURCE,
             ("model", "config", "precision")),
            ("model_tokenizer", "Waltzer's bundled byte-level BPE tokenizer.", _TOKENIZER_SOURCE,
             ("tokenizer", "storage", "pairs", "pretokenization")),
        ):
            package = staging / directory
            package.mkdir()
            (package / "__init__.py").write_text(f'"""{description}"""\n', encoding="utf-8")
            for module in modules:
                copyfile(source / f"{module}.py", package / f"{module}.py")

        if include_weights:
            from safetensors.torch import save_file

            weights = checkpoint["model"]
            if int8:
                from quantization import INT8_FORMAT, prepare_int8_model, quantize_weights

                weights = quantize_weights(weights)
                # Check that the release loader can assign every exported tensor.
                with torch.device("meta"):
                    reference = LanguageModel(release["vocab_size"], _model_config(release["model_settings"]))
                    prepare_int8_model(reference)
                reference.load_state_dict(weights, assign=True)
                save_file(weights, str(staging / "model.safetensors"), metadata={"weight_format": INT8_FORMAT})
            else:
                if fp16:
                    weights = {name: tensor.to(torch.float16) for name, tensor in weights.items()}
                save_file({name: tensor.contiguous() for name, tensor in weights.items()},
                          str(staging / "model.safetensors"))
            notes = _checkpoint_notes(checkpoint)
            with (staging / "README.md").open("a", encoding="utf-8") as readme:
                readme.write(notes)
                if int8:
                    readme.write("\nThis local variant stores matrix and convolution weights as row-wise INT8. "
                                 "Layers dequantize weights on demand; this is not an integer-kernel runtime. "
                                 "The loss above, if present, is for the source FP32 checkpoint.\n")
                if fp16:
                    readme.write("\nThis local variant stores weights and runs the model in FP16; "
                                 "sampling uses FP32. The loss above, if present, "
                                 "is for the source FP32 checkpoint.\n")
        _require_new_output(output)
        staging.rename(output)


def main() -> None:
    """Parse the release inputs and report preparation errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="latest or best pretraining checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="new release directory")
    parser.add_argument("--tokenizer", type=Path, default=_DEFAULT_TOKENIZER, help="override the source tokenizer JSON")
    parser.add_argument("--include-weights", action="store_true", help="export weights and record checkpoint statistics")
    weight_format = parser.add_mutually_exclusive_group()
    weight_format.add_argument("--int8", action="store_true", help="store matrix and convolution weights as row-wise INT8")
    weight_format.add_argument("--fp16", action="store_true", help="store FP16 weights and run inference in FP16")
    args = parser.parse_args()
    if (args.int8 or args.fp16) and not args.include_weights:
        parser.error("--int8 and --fp16 require --include-weights")
    try:
        _prepare(args.checkpoint, args.tokenizer, args.output, include_weights=args.include_weights,
                 int8=args.int8, fp16=args.fp16)
    except (OSError, RuntimeError, TypeError, ValueError, UnpicklingError) as error:
        parser.exit(1, f"Could not prepare release: {error}\n")


if __name__ == "__main__":
    main()
