"""Expand a pinned 32K assistant checkpoint into a new local planning lab.

Recipes supply their own checkpoint, config and step pins to fork(). This CLI
only accepts the frozen combined-words checkpoint:

uv run --locked python scripts/waltzer_assistant/think_base.py \
    "$lab/combined-words/step-12000.pt" "$new_lab"

Only the model crosses this boundary. Plans, optimizer state and training cursors
belong to the old vocabulary. The new lab starts with a fresh FP32 training base.
"""

import argparse
import ctypes
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from model_tokenizer.tokenizer import Tokenizer
from posttrain import _state
from safetensors.torch import save_file
from shared.model import LanguageModel
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase
from tool_calling.training import _base_model

# CLI pins include architecture settings that don't change tensor shapes.
_CONFIG = '617e89506f5a5da9c740cbe071a5f5950421200ea3cb923498856a6696ededf4'
_CHECKPOINT = '8a1567948b9dcf5cd1f7930eb0aa0418c449a6a8d8f448dd57e744b0ef0c6b84'
_OLD_SIZE = 32768
_ADDED = ('<THINK>', '<END_THINK>', *(f'<RESERVED_{i:02d}>' for i in range(62)))
_EMBEDDING = 'embeddings.token_embedding.weight'
_BIAS = 'prediction.bias'


def _read_parent(source, device, *, checkpoint_sha256, config_sha256, step):
    """Validate the recipe's pins and bind the checkpoint to its lab's base and tokenizer."""
    directory = source.parent.parent / 'base'
    if _sha256(source) != checkpoint_sha256:
        raise ValueError('Checkpoint does not match the pinned SHA-256')
    if _sha256(directory / 'config.json') != config_sha256:
        raise ValueError('Parent config does not match the pinned SHA-256')
    base = ToolBase.load(directory)
    snapshot = _state(source)
    identity = snapshot['identity']
    if type(step) is not int or step <= 0 or type(snapshot['step']) is not int or snapshot['step'] != step:
        raise ValueError('Expected a checkpoint at the pinned positive training step')
    if (identity['base'] != _sha256(directory / 'model.safetensors')
            or identity['tokenizer'] != base.tokenizer_sha256):
        raise ValueError('Checkpoint and parent base do not match')
    base.read_tokenizer()
    tokenizer = Tokenizer.load(directory / 'tokenizer.json')
    if (base.vocab_size != _OLD_SIZE or tokenizer.vocab_size != _OLD_SIZE
            or base.eod_token_id != 32767 or tokenizer.control_token_ids['<END_OF_DOCUMENT>'] != 32767):
        raise ValueError('Unexpected parent vocabulary or end-of-document ID')
    if any(name in tokenizer.control_token_ids for name in _ADDED):
        raise ValueError('Planning tokens would overwrite existing control IDs')

    # Strictly check the original keys and shapes without initializing a second model.
    with torch.device('meta'):
        model = LanguageModel(base.vocab_size, base.config)
    if any(value.dtype != torch.float32 for value in snapshot['model'].values()):
        raise ValueError('Expected an unfused FP32 assistant checkpoint')
    model.load_state_dict(snapshot['model'], assign=True)
    weights = {name: value.to(device) for name, value in model.state_dict().items()}
    if not torch.stack([value.isfinite().all() for value in weights.values()]).all():
        raise ValueError('Non-finite parent weights')
    manifest = json.loads((directory / 'config.json').read_bytes())
    count = sum(p.numel() for p in model.parameters())
    if count != manifest['parameter_count']:
        raise ValueError('Unexpected parent parameter count')
    origin = {'source': str(source), 'sha256': checkpoint_sha256, 'identity': identity,
              'step': snapshot['step'], 'total': snapshot['total'], 'config_sha256': config_sha256,
              'vocab_size': base.vocab_size, 'parameter_count': count}
    return manifest, tokenizer, weights, origin


def _extend(tokenizer, weights):
    """Seed two low-prior boundary tokens; leave the unused rows silent."""
    controls = dict(tokenizer.control_token_ids)
    controls.update({name: i for i, name in enumerate(_ADDED, start=_OLD_SIZE)})
    expanded = replace(tokenizer, control_token_ids=controls)
    table = weights[_EMBEDDING]
    rows = table.new_zeros((len(_ADDED), table.size(1)))
    bias = weights[_BIAS].new_full((len(_ADDED),), -10000.)
    # Mix the framing cue with ordinary words so neither row copies a learned action.
    for i, (cue, words) in enumerate((('<TOOL_CALL>', ' think plan'), ('<ASSISTANT>', ' answer reply'))):
        ids = torch.tensor(tokenizer.encode(words), device=table.device)
        rows[i] = table[controls[cue]].lerp(table.index_select(0, ids).mean(0), .5)
        bias[i] = -5.
    if torch.equal(rows[0], rows[1]) or not rows[:2].isfinite().all():
        raise ValueError('Invalid boundary initialization')
    return expanded, {**weights, _EMBEDDING: torch.cat((table, rows)),
                      _BIAS: torch.cat((weights[_BIAS], bias))}


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def _save_base(directory, manifest, tokenizer, weights, device):
    """Reopen the staged artifacts through the same loaders used by post-training."""
    directory.mkdir()
    tokens = directory / 'tokenizer.json'
    model = directory / 'model.safetensors'
    config = directory / 'config.json'
    tokenizer.save(tokens)
    save_file(weights, str(model))
    count = manifest['parameter_count'] + len(_ADDED) * (manifest['model_settings']['embedding_dim'] + 1)
    updated = {**manifest, 'vocab_size': 32832, 'parameter_count': count, 'tokenizer_sha256': _sha256(tokens)}
    _write_json(config, updated)
    base = ToolBase.load(directory)
    base.read_tokenizer()
    saved = Tokenizer.load(tokens)
    if (saved != tokenizer or saved.vocab_size != base.vocab_size or base.eod_token_id != 32767
            or [saved.control_token_ids[name] for name in _ADDED] != list(range(_OLD_SIZE, 32832))):
        raise ValueError('Saved tokenizer changed during migration')
    restored = _base_model(base, device)
    if sum(p.numel() for p in restored.parameters()) != json.loads(config.read_bytes())['parameter_count']:
        raise ValueError('Incorrect expanded parameter count')
    for name, tensor in restored.state_dict().items():
        if not torch.equal(tensor.view(torch.int32), weights[name].view(torch.int32)):
            raise ValueError(f'Weight changed during export: {name}')
    return {'base': _sha256(model), 'tokenizer': base.tokenizer_sha256, 'config_sha256': _sha256(config),
            'parameter_count': count, 'vocab_size': base.vocab_size}


def _publish(stage, destination):
    """Linux RENAME_NOREPLACE also protects an empty lab created during export."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    at_fdcwd, no_replace = -100, 1
    if rename(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(destination), no_replace):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)


@torch.inference_mode()
def fork(source, destination, *, checkpoint_sha256, config_sha256, step):
    """Publish a new lab atomically from a pinned lab/run/checkpoint and lab/base/config.json."""
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    device = torch.device('cuda', torch.cuda.current_device())
    manifest, tokenizer, weights, origin = _read_parent(
        source.resolve(strict=True), device,
        checkpoint_sha256=checkpoint_sha256, config_sha256=config_sha256, step=step,
    )
    expanded, extended = _extend(tokenizer, weights)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / 'lab'
        stage.mkdir()
        origin['new'] = _save_base(stage / 'base', manifest, expanded, extended, device)
        _write_json(stage / 'origin.json', origin)
        _publish(stage, destination)
    print('FORKED', destination, origin['new'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_checkpoint', type=Path)
    parser.add_argument('new_lab', type=Path)
    args = parser.parse_args()
    fork(args.source_checkpoint, args.new_lab,
         checkpoint_sha256=_CHECKPOINT, config_sha256=_CONFIG, step=12000)
