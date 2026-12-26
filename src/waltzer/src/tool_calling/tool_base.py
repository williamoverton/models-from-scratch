"""Read Waltzer base releases and their assistant checkpoints."""

import json
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

from shared.config import ModelConfig

DEFAULT_BASE_DIR = Path("trained-models/releases/waltzer-v1.1-54M-base")


@dataclass(frozen=True)
class ToolBase:
    directory: Path
    config: ModelConfig
    vocab_size: int
    eod_token_id: int
    tokenizer_sha256: str

    @classmethod
    def load(cls, directory: Path) -> "ToolBase":
        path = directory / "config.json"
        try:
            manifest = json.loads(path.read_bytes())
            if not isinstance(manifest, dict) or manifest.get("model_type") != "waltzer":
                raise ValueError("Expected a Waltzer release config.")
            tokenizer_sha256 = manifest["tokenizer_sha256"]
            vocab_size = manifest["vocab_size"]
            eod = manifest["eod_token_id"]
            if type(vocab_size) is not int or type(eod) is not int or not 0 <= eod < vocab_size:
                raise ValueError("Invalid release vocabulary size or end-of-document ID.")
            return cls(directory, ModelConfig.from_mapping(manifest["model_settings"]), vocab_size,
                       eod, tokenizer_sha256)
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"Cannot use Waltzer Base at {directory}: {error}") from error

    def read_tokenizer(self) -> bytes:
        path = self.directory / "tokenizer.json"
        try:
            data = path.read_bytes()
            if sha256(data).hexdigest() != self.tokenizer_sha256:
                raise ValueError("Does not match the SHA-256 in the release config.")
            return data
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot use Waltzer Base tokenizer {path}: {error}") from error


def load_assistant(lab: Path, path: Path):
    """Load a complete assistant for evaluation, leaving optimizer arrays mapped on disk."""
    import torch
    from model_tokenizer import Tokenizer
    from safetensors import safe_open
    from shared.model import LanguageModel

    base = ToolBase.load(lab / "base")
    tokenizer_path = base.directory / "tokenizer.json"
    tokenizer = Tokenizer.load(tokenizer_path)
    with tokenizer_path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != base.tokenizer_sha256:
            raise ValueError("Tokenizer mismatch")

    device = torch.device("cuda", torch.cuda.current_device())
    base_path = base.directory / "model.safetensors"
    with torch.device("meta"):
        model = LanguageModel(base.vocab_size, base.config)
    # Check the release header without materializing a second set of weights.
    with safe_open(str(base_path), framework="pt", device="cpu") as archive:
        expected = model.state_dict()
        if ((archive.metadata() or {}).get("weight_format") is not None
                or set(archive.keys()) != expected.keys()
                or any(archive.get_slice(key).get_dtype() != "F32"
                       or archive.get_slice(key).get_shape() != list(value.shape)
                       for key, value in expected.items())):
            raise ValueError(f"Expected a matching unquantized FP32 Waltzer Base at {base_path}")

    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    with base_path.open("rb") as stream:
        if (state["identity"]["base"] != file_digest(stream, "sha256").hexdigest()
                or state["identity"]["tokenizer"] != base.tokenizer_sha256):
            raise ValueError("Assistant checkpoint belongs to another base")
    model.load_state_dict(state["model"], strict=True, assign=True)
    return model.to(device=device, dtype=torch.float32).eval(), tokenizer
