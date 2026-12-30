"""Pack a Waltzer v1.1 checkpoint for a WebGPU decoder with depth reads and a copy head."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from prepare import (
    _DEFAULT_TOKENIZER, _RELEASE, _character_classes, _require_new_output,
    _validate_checkpoint, _validate_tokenizer,
)
from shared.config import ModelConfig
from shared.model import LanguageModel


def _assistant_config(base: Path, checkpoint: dict, release: dict) -> dict:
    """Accept only the expanded assistant fork, with its original base and tokenizer."""
    config = json.loads((base / "config.json").read_bytes())
    identity = checkpoint["identity"]
    with (base / "model.safetensors").open("rb") as stream:
        if identity["base"] != file_digest(stream, "sha256").hexdigest():
            raise ValueError("Assistant checkpoint belongs to a different base.")
    if (config["model_settings"] != release["model_settings"]
            or config["attention"] != release["attention"]
            or config["vocab_size"] != release["vocab_size"] + 64
            or config["eod_token_id"] != release["eod_token_id"]
            or config["tokenizer_sha256"] != identity["tokenizer"]):
        raise ValueError("Expected the expanded Waltzer v1.1 assistant and its tokenizer.")
    return config


def export_webgpu(checkpoint_path: Path, output: Path, *, assistant: bool = False) -> None:
    """Write a length-prefixed JSON header and one FP16 storage buffer, never optimizer state."""
    _require_new_output(output)
    config = json.loads((_RELEASE / "config.json").read_bytes())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if assistant:
        base = checkpoint_path.parent.parent / "base"
        config = _assistant_config(base, checkpoint, config)
        tokenizer = base / "tokenizer.json"
        step = checkpoint["step"]
        variant = "assistant"
    else:
        _validate_checkpoint(checkpoint, config)
        tokenizer = _DEFAULT_TOKENIZER
        step = checkpoint["step"] if checkpoint["kind"] == "best" else checkpoint["progress"]["step"]
        variant = "base"
    _validate_tokenizer(tokenizer, config)

    # Reuse the canonical Q/K/V ordering without allocating a second model.
    with torch.device("meta"):
        model = LanguageModel(config["vocab_size"], ModelConfig.from_mapping(config["model_settings"]))
    model.load_state_dict(checkpoint["model"], assign=True)
    if sum(p.numel() for p in model.parameters()) != config["parameter_count"]:
        raise ValueError("Parameter count differs from the selected snapshot config.")
    model.fuse_qkv_for_inference()
    tensors = model.state_dict()
    offsets = {}
    length = 0
    for name, tensor in tensors.items():
        offsets[name] = length
        # Each row-major tensor starts on a 16-byte boundary. Offsets count half elements.
        length += (tensor.numel() + 7) // 8 * 8
    weights = np.zeros(length, dtype="<f2")
    for name, tensor in tensors.items():
        start = offsets[name]
        weights[start:start + tensor.numel()] = tensor.numpy().reshape(-1)
    if not np.isfinite(weights).all():
        raise ValueError("Checkpoint weights cannot be represented as finite FP16 values.")

    header = json.dumps({
        "format": f"waltzer-v1.1-54M-{variant}/f16-3", "step": step, "offsets": offsets,
        "shapes": {name: list(tensor.shape) for name, tensor in tensors.items()},
        "modelSettings": config["model_settings"], "parameterCount": config["parameter_count"],
        "vocabSize": config["vocab_size"], "eodTokenId": config["eod_token_id"],
        "tokenizerSha256": config["tokenizer_sha256"],
        "attention": config["attention"],
        "predictionWeight": "embeddings.token_embedding.weight",
        "sha256": sha256(weights).hexdigest(), "tokenizer": json.loads(tokenizer.read_bytes()),
        "characterClasses": _character_classes(),
    }, separators=(",", ":")).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        with staged.open("wb") as stream:
            stream.write(len(header).to_bytes(4, "little"))
            stream.write(header)
            stream.write(weights)
        _require_new_output(output)
        staged.rename(output)
    print(f"Packed update {step:,} into {output} ({weights.nbytes:,} weight bytes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="best/latest pretraining checkpoint or assistant snapshot")
    parser.add_argument("output", type=Path, help="new .waltzer file")
    parser.add_argument("--assistant", action="store_true", help="use the expanded assistant and its lab's base/")
    args = parser.parse_args()
    export_webgpu(args.checkpoint, args.output, assistant=args.assistant)
