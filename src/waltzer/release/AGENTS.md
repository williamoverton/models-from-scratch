# Release maintenance

- Follow the [packaging guide](../docs/release.md). This is assembler source. Only the staged directory is distributable. Keep `prepare.py`'s explicit file list and append checkpoint statistics there, never in the source card.
- Keep `config.json` bound to the trained tokenizer and full checkpoint mapping. Copy model and decoding modules unchanged from `../src/shared/`. Include new runtime imports in the staging list. A standalone bundle must not depend on a workspace install.
- Keep local `quantization.py`'s row-wise weight keys paired with its loader. The core's `queries` matrix is a direct parameter on a block list, not a child layer weight. Keep the tied embedding only once.
- When changing cache semantics, compare ONNX prefill and incremental scores against the complete PyTorch distribution. Keep pointer IDs and keys aligned. Depth history resets for each pass.
- Treat native WebGPU snapshots as a separate wire format. Change both format tags on incompatible updates. Keep shapes, element offsets, QKV order and group scales in sync with the decoder contract. Never overwrite a staged release or an archived bundle.
- Keep the base and expanded assistant WebGPU prefixes distinct through quantization. Use the assistant lab's own verified tokenizer, not the release tokenizer. Pack model tensors only, never training state.
