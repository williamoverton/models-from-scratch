"""Convert a Waltzer FP16 browser snapshot to grouped, symmetric INT8 weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


_GROUP = 64


def quantize_webgpu(source: Path, output: Path) -> None:
    """Pack signed bytes followed by one FP32 absolute maximum per 64 weights."""
    with source.open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(4), "little")))
        model, _, layout = header["format"].partition("/")
        if model not in ("waltzer-v1.1-54M-base", "waltzer-v1.1-54M-assistant") or layout != "f16-3":
            raise ValueError("Expected a Waltzer v1.1 FP16 browser snapshot (f16-3).")
        weights = np.fromfile(stream, dtype="<f2")
    if sha256(weights).hexdigest() != header["sha256"]:
        raise ValueError("FP16 weight checksum failed.")

    # Align each tensor independently so a gate never shares a scale with its neighbour.
    offsets = header["offsets"]
    names = sorted(offsets, key=offsets.get)
    starts = [offsets[name] for name in names]
    ends = starts[1:] + [weights.size]
    groups = sum((end - start + _GROUP - 1) // _GROUP for start, end in zip(starts, ends))
    packed = np.zeros((groups, _GROUP), dtype=np.int8)
    scales = np.empty(groups, dtype="<f4")
    cursor = 0
    for name, start, end in zip(names, starts, ends):
        offsets[name] = cursor * _GROUP
        count = (end - start + _GROUP - 1) // _GROUP
        values = np.zeros((count, _GROUP), dtype=np.float32)
        values.ravel()[:end - start] = weights[start:end]
        peak = scales[cursor:cursor + count]
        np.abs(values).max(axis=1, out=peak)
        # Zero groups stay zero. WebGPU's unpack4x8snorm divides by 127 on load.
        np.divide(values, peak[:, None], out=values, where=peak[:, None] != 0)
        np.rint(values * 127, out=values)
        packed[cursor:cursor + count] = values
        cursor += count

    digest = sha256(packed)
    digest.update(scales)
    header.update(format=f"{model}/int8-g64-3", groupSize=_GROUP,
                  scalesByteOffset=packed.nbytes, sha256=digest.hexdigest())
    metadata = json.dumps(header, separators=(",", ":")).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        with staged.open("wb") as stream:
            stream.write(len(metadata).to_bytes(4, "little"))
            stream.write(metadata)
            stream.write(packed)
            stream.write(scales)
        # Publish only a complete file, without overwriting another snapshot.
        output.hardlink_to(staged)
    print(f"Packed update {header['step']:,} into {output} ({output.stat().st_size:,} bytes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="FP16 .waltzer export")
    parser.add_argument("output", type=Path, help="new INT8 .waltzer file")
    args = parser.parse_args()
    quantize_webgpu(args.source, args.output)
