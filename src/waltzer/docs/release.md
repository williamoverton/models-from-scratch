# Package Waltzer v1.1

[Waltzer guides](README.md)

Run these commands from the workspace root, in the same shell. Use the trained `trained-models/tokenizers/waltzer-v1.1-32k.json`. A different vocabulary of the same size won't work: preparation checks its SHA-256, the checkpoint settings and all tensor names and shapes against the [frozen release config](../release/config.json).

## Select a checkpoint

Use a checkpoint trained with an **8,192-token context**. The 32,768-token pack width does not determine model context. Archived 1,024-token checkpoints such as `copy-01` are incompatible with this release.

The [v1.1 reference](../../../EXPERIMENTS_LOG.md#29-december--waltzer-v11-closeout) is `w11-8k-01` at update **1,215,000**. Its local FP32 bundle is `trained-models/releases/waltzer-v1.1-54M-base-1215000`. The suffix identifies the update, not a different architecture. Check **Released checkpoint** in the bundled README before comparing results. On the training machine the unsuffixed directory holds the earlier 650,000-update comparison.

To rebuild the reference from the archived snapshot on that machine, set these variables and skip to [building a bundle](#build-a-standalone-bundle):

```sh
run=trained-models/waltzer/remote/w11-8k-01
snapshot=3cd709b42b53d0b864401bc27603365dc4865d33d395fecc12539f4db73c685b
checkpoint="trained-models/waltzer/evaluations/w11-8k-01/$snapshot/pretrain-best.pt"
```

### Other checkpoints

For a local run, select the lowest validation loss or change `pretrain-best.pt` to `pretrain-latest.pt` for the last save. A completed checkpoint is safe to read while training continues.

```sh
run=trained-models/waltzer/runs/waltzer-v1.1-54M-base-ctx8192
checkpoint="$run/pretrain-best.pt"
```

Alternatively, with [R2 access configured](remote-training.md), fetch a committed snapshot from an 8,192-token run. This restores local history and prints the verified checkpoint paths. It does not rent a GPU. Paste one printed `.pt` path at the prompt, not a directory or a wildcard over previous generations.

```sh
printf 'Remote run name: '
read -r name
uv run --locked waltzer-remote fetch "$name"
run="trained-models/waltzer/remote/$name"
printf 'Checkpoint path: '
read -r checkpoint
```

## Build a standalone bundle

Choose a new destination for each export. The default with `--include-weights` is FP32. Omit that flag to stage code, tokenizer and card without weights or checkpoint statistics.

```sh
release=src/waltzer/release
bundle=trained-models/releases/waltzer-v1.1-54M-base-export
uv run --locked python "$release/prepare.py" --checkpoint "$checkpoint" \
  --include-weights --output "$bundle"
uv run --locked python "$bundle/generate.py" 'The city of Nottingham' --max-new-tokens 64
```

The CUDA runner streams up to end-of-document or 8,192 tokens including the prompt. The [standalone model card](../release/README.md) covers dependencies and sampling. Only distribute the completed output directory. Preparation copies inference source and writes `model.safetensors`, not optimizer state. It appends the selected update and only reports validation loss when the checkpoint records it for that update. It never uploads files.

For a precision comparison, use the same fixed checkpoint for all exports. A live run can replace a best or latest file between commands.

```sh
uv run --locked python "$release/prepare.py" --checkpoint "$checkpoint" \
  --include-weights --fp16 --output "$bundle-fp16"
uv run --locked python "$release/prepare.py" --checkpoint "$checkpoint" \
  --include-weights --int8 --output "$bundle-int8"
```

Run each bundle's own `generate.py`. FP16 runs without autocast. FP32 and INT8 use FP16 autocast, and all three sample in FP32. Local INT8 stores embedding, linear and convolution weights with one scale per output row. It dequantizes on demand rather than using integer kernels. Depth queries and the pointer's no-copy vector stay FP32.

## Plot validation loss

Pick a completed validation update in the selected run, not necessarily its last save. The plot needs at least two validation points and ends exactly at the requested step. SQLite supplies precise metrics. Local logs can supply additional early points.

```sh
printf 'Validation update: '
read -r step
uv run --locked python "$release/plot_validation.py" "$run" \
  --through-step "$step" > "$bundle-validation-$step.svg"
```

## Export ONNX

Start from the standalone FP32 bundle. Replace the graph and its metadata together. `--verify` compares prompt and incremental scores with full-prefix PyTorch. The caller must stop at 8,192 tokens, counting the prompt.

```sh
uv run --locked --with onnx --with onnxruntime python "$release/export_onnx.py" \
  "$bundle" "$bundle-onnx" --verify
```

Load `model.onnx` with its matching `model.json`. Initialize the listed cache slots with their declared shapes and dtypes. Feed the prompt once at offset zero, then one token per call, updating the absolute offset and passing back the returned state. The cache includes pointer keys and token IDs as well as attention and convolution history. The graph computes depth reads within each pass. The last-position scores already include copy probability.

## Pack native WebGPU weights

This route starts from the pretraining checkpoint, not the ONNX graph or local INT8 bundle. It produces data files, not a browser runtime.

```sh
uv run --locked python "$release/export_webgpu.py" "$checkpoint" "$bundle-fp16.waltzer"
uv run --locked python "$release/quantize_webgpu.py" \
  "$bundle-fp16.waltzer" "$bundle-int8.waltzer"
```

The playground's **experimental assistant** is a separate snapshot. Keep the lab's `base/` directory next to the run directory. The exporter checks the parent weights and uses the expanded tokenizer. `step-92` counts updates on the final branch, not pretraining.

```sh
lab=trained-models/waltzer/assistant-think-20261225
assistant=trained-models/releases/waltzer-v1.1-assistant-92
uv run --locked python "$release/export_webgpu.py" --assistant \
  "$lab/overnight-20261228-evidence/step-92.pt" "$assistant-fp16.waltzer"
uv run --locked python "$release/quantize_webgpu.py" \
  "$assistant-fp16.waltzer" "$assistant-int8.waltzer"
```

Read a four-byte little-endian JSON byte length, the UTF-8 header, then the payload. Require the `waltzer-v1.1-54M-base/` (32,768 IDs) or `waltzer-v1.1-54M-assistant/` (32,832 IDs) format prefix and the matching layout. Both use 32,767 for end of document. Only the assistant supports [framed conversations and inert tool proposals](assistant-experiments.md#chat-in-the-terminal).

- `f16-3`: row-major FP16 tensors, aligned to 16 bytes. Offsets count half elements.
- `int8-g64-3`: signed bytes grouped independently per tensor, padded to 64 elements. Offsets count signed bytes. Starting at `scalesByteOffset` in the payload, each group has one little-endian FP32 absolute maximum. Multiply the signed value by that maximum divided by 127.

Use `shapes` for logical sizes, not the distance between padded offsets. The header carries the tokenizer, Unicode classes, model settings and payload SHA-256. The decoder must implement the [Waltzer architecture](architecture.md), including all queries then keys then values in head order for fused QKV, separate pass gates, depth reads and cross-loop attention. Reuse the embedding table with `prediction.bias`, then mix in the causal pointer, summing repeated token IDs. A vocabulary-only decoder cannot consume these snapshots.
