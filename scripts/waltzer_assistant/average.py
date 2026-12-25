"""Average frozen related checkpoints for inference only. Never average optimizer state.

uv run --locked python scripts/waltzer_assistant/average.py "$lab/smooth-transfer/step-24000.pt" \
    "$lab"/transfer-words/step-{16000,18000,20000,22000,24000}.pt
"""

import argparse
from pathlib import Path

import torch
from posttrain import _state
from shared._checkpoint_io import atomic_save, lock_run
from tool_calling.prepare_data import _sha256


@torch.inference_mode()
def average(output, sources):
    """Compute one equally weighted FP32 mean on CUDA, paging in one source at a time."""
    if len(set(sources)) != len(sources) or len(sources) < 2:
        raise ValueError('Use distinct frozen snapshots')
    output.parent.mkdir(exist_ok=True)
    with lock_run(output.parent):
        if output.exists() or output.name == 'latest.pt':
            raise ValueError('Choose a fresh inference-only filename')
        origin = []
        for i, path in enumerate(sources):
            if not path.name.startswith('step-') or path.parent.parent != output.parent.parent:
                raise ValueError('Use frozen steps from the same research directory')
            snapshot = _state(path)
            state = snapshot['model']
            identity = {k: snapshot['identity'][k] for k in ('base', 'tokenizer')}
            if i == 0:
                base = identity
                model = {k: value.to('cuda') for k, value in state.items()}
            else:
                if base != identity or state.keys() != model.keys():
                    raise ValueError('Mismatched model or tokenizer')
                for name, value in state.items():
                    model[name].lerp_(value.to('cuda'), 1 / (i + 1))
            origin.append({'file': f'{path.parent.name}/{path.name}', 'sha256': _sha256(path),
                           'total': snapshot['total']})
        atomic_save(output, {'identity': base, 'averaged': origin, 'model': model})
    print('AVERAGED', output, len(origin), _sha256(output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('sources', type=Path, nargs='+')
    args = parser.parse_args()
    average(args.output, args.sources)
