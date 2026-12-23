"""At what distance does real text still help, even for tokens that cannot be copied?"""

import argparse
from hashlib import sha256
from pathlib import Path
from threading import Event

import numpy as np
import torch
from torch.nn import functional as F

from shared.config import checkpoint_config
from shared.model import LanguageModel
from shared.precision import autocast

from .config import PretrainConfig
from .context_quality import _excerpts
from .pretrain_mix import SOURCES
from .pretrain_packs import inspect_bundle


def _loss(model, ids):
    """Return the 64 individual suffix losses, using the full preceding context."""
    inputs = ids[:, :-1]
    scores = model.scores(inputs, model.hidden(inputs), (slice(None), slice(-64, None)))
    return F.cross_entropy(scores.float().flatten(0, 1), ids[:, -64:].flatten(),
                           reduction='none').view(-1, 64)


def _seen(ids):
    """Mark target IDs occurring strictly earlier, including earlier suffix tokens."""
    matches = ids[:, -64:, None] == ids[:, None, :-1]
    return matches.tril(diagonal=ids.size(1) - 65).any(-1)


@torch.inference_mode()
def measure(model, validation, eod, final):
    """Keep each suffix fixed and vary only the prefix, within the same source."""
    rows, fingerprints = [], []
    for index, source in enumerate(SOURCES):
        passages = _excerpts(validation[source], index, eod, final, distant=True)
        fingerprints.append(sha256(passages).hexdigest())
        ids = torch.as_tensor(passages, dtype=torch.long, device='cuda')
        other = ids.roll(1, 0)
        for real, foil in zip(ids.split(4), other.split(4), strict=True):
            losses = [_loss(model, real)]
            for gap in (32, 192, 384):
                # Preserve the immediate lead-in as well as the 64 scored tokens.
                cut = real.size(1) - 64 - gap
                swapped = torch.cat((foil[:, :cut], real[:, cut:]), 1)
                losses.append(_loss(model, swapped))
            # At the farthest gap, separate help from real text vs damage from a splice.
            losses.append(_loss(model, real[:, cut:]))
            # 0: unavailable in either history, 1: real only, 2: swapped only, 3: both.
            availability = _seen(real).int() + 2 * _seen(swapped).int()
            rows.append(torch.stack([*losses, availability], dim=0))
    full, gap32, gap192, gap384, truncated, kind = torch.cat(rows, dim=1).cpu().numpy()
    if not all(np.isfinite(v).all() for v in (full, gap32, gap192, gap384, truncated)):
        raise FloatingPointError('Non-finite long-context losses')
    return dict(sources=SOURCES, fingerprints=fingerprints, full=full, gap32=gap32,
                gap192=gap192, gap384=gap384, truncated=truncated, kind=kind.astype(np.uint8))


def main():
    """Evaluate one frozen research snapshot without touching training or other scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    path = args.checkpoint
    saved = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    meta = saved['metadata']
    step = saved['step'] if saved['kind'] == 'best' else saved['progress']['step']
    split = 'final' if args.final else 'periodic'
    output = path.parent / f'distant-{split}-{step}.npz'
    if output.exists():
        raise FileExistsError(output)
    stop = Event()
    config = checkpoint_config(meta['settings'])
    bundle = inspect_bundle(**PretrainConfig().pack_dirs(), stop_event=stop, context_length=config.context_length)
    if (bundle.manifest_sha256, bundle.tokenizer_sha256) != (meta['manifest_sha256'], meta['tokenizer_sha256']):
        raise ValueError('Evaluation needs the identical datasets and tokenizer.')
    validation = bundle.open_training(stop, verify_shards=False).validation
    model = LanguageModel(meta['vocab_size'], config).cuda().eval()
    model.load_state_dict(saved['model'])
    with autocast():
        result = measure(model, validation, bundle.tokenizer.control_token_ids['<END_OF_DOCUMENT>'], args.final)
    with output.open('xb') as stream:
        np.savez(stream, step=step, checkpoint=str(path), tokenizer=meta['tokenizer_sha256'], **result)
    print(output, 'suffix NLL', result['full'].mean(), 'gains',
          {k: float((result[k] - result['full']).mean()) for k in ('gap32', 'gap192', 'gap384', 'truncated')})


if __name__ == '__main__':
    main()
