"""Read the artifacts needed to initialize tool training from a Waltzer release."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from shared.config import ModelConfig

DEFAULT_BASE_DIR = Path("trained-models/releases/waltzer-40m-base-local")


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
            raise ValueError(f"Cannot use Waltzer Base at {directory}: {error} "
                             "Pass --base-dir <FP32-release-directory>.") from error

    def read_tokenizer(self) -> bytes:
        path = self.directory / "tokenizer.json"
        try:
            data = path.read_bytes()
            if sha256(data).hexdigest() != self.tokenizer_sha256:
                raise ValueError("Does not match the SHA-256 in the release config.")
            return data
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot use Waltzer Base tokenizer {path}: {error} "
                             "Pass --base-dir <FP32-release-directory>.") from error
