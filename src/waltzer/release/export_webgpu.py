"""Pack a Waltzer v1.1 checkpoint for a WebGPU decoder with depth reads and a copy head."""

import argparse
from hashlib import sha256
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


def export_webgpu(checkpoint_path: Path, output: Path) -> None:
    """Write a length-prefixed JSON header and one FP16 storage buffer, never optimizer state."""
    _require_new_output(output)
    config = json.loads((_RELEASE / "config.json").read_bytes())
    _validate_tokenizer(_DEFAULT_TOKENIZER, config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    _validate_checkpoint(checkpoint, config)
    step = checkpoint["step"] if checkpoint["kind"] == "best" else checkpoint["progress"]["step"]

    # Reuse the canonical Q/K/V ordering without allocating a second model.
    with torch.device("meta"):
        model = LanguageModel(config["vocab_size"], ModelConfig.from_mapping(config["model_settings"]))
    model.load_state_dict(checkpoint["model"], assign=True)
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
        "format": "waltzer-v1.1-54M-base/f16-3", "step": step, "offsets": offsets,
        "shapes": {name: list(tensor.shape) for name, tensor in tensors.items()},
        "modelSettings": config["model_settings"], "parameterCount": config["parameter_count"],
        "vocabSize": config["vocab_size"], "eodTokenId": config["eod_token_id"],
        "tokenizerSha256": config["tokenizer_sha256"],
        "attention": config["attention"],
        "predictionWeight": "embeddings.token_embedding.weight",
        "sha256": sha256(weights).hexdigest(), "tokenizer": json.loads(_DEFAULT_TOKENIZER.read_bytes()),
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
    parser.add_argument("checkpoint", type=Path, help="best or latest v1.1 pretraining checkpoint")
    parser.add_argument("output", type=Path, help="new .waltzer file")
    args = parser.parse_args()
    export_webgpu(args.checkpoint, args.output)
