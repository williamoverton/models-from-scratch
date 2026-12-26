"""Continue a category with new items. Keep free text separate from word ranking."""

import argparse
import json
from hashlib import sha256
from itertools import batched
from pathlib import Path

import torch
from model_tokenizer import Tokenizer
from shared.config import checkpoint_config
from shared.decoding import GraphDecode, Sampling, repetition_mask
from shared.model import LanguageModel
from shared.precision import amp_dtype, autocast

from .coherence import _scores
from .train_tokenizer import TOKENIZER

# First two examples go into the prompt. The remaining six are for scoring only:
# they never constrain the words the sampler can produce.
_BANKS = (
    {
        'Mammals': 'Cow Monkey Elephant Tiger Horse Dog Dolphin Rabbit',
        'Trees': 'Oak Pine Willow Birch Maple Elm Beech Cedar',
        'Musical instruments': 'Piano Violin Guitar Drums Flute Harp Trumpet Saxophone',
        'European countries': 'Spain Greece France Germany Poland Italy Portugal Sweden',
        'Sports': 'Basketball Tennis Golf Football Cricket Rugby Baseball Hockey',
        'Body parts': 'Arm Foot Hand Leg Finger Thumb Nose Ear',
        'Vehicles': 'Truck Bus Car Train Van Motorcycle Bicycle Taxi',
        'Clothing': 'Shirt Dress Skirt Jacket Coat Trousers Sweater Hat',
    },
    {
        'Insects': 'Ant Moth Bee Beetle Wasp Butterfly Fly Cricket',
        'Vegetables': 'Carrot Pea Potato Cabbage Broccoli Spinach Onion Lettuce',
        'Capital cities': 'Paris London Berlin Madrid Rome Ottawa Tokyo Athens',
        'Languages': 'English German French Spanish Italian Japanese Arabic Greek',
        'Metals': 'Gold Iron Silver Copper Aluminium Tin Zinc Lead',
        'Occupations': 'Nurse Teacher Doctor Driver Pilot Farmer Baker Carpenter',
        'Kitchen utensils': 'Spoon Tongs Knife Fork Spatula Whisk Ladle Peeler',
        'Gemstones': 'Ruby Diamond Emerald Sapphire Opal Topaz Amethyst Garnet',
    },
)
_SEEDS = (42, 1729, 5183, 9031)
_LIMIT = 48


def _sample(model, tokenizer, prompt, seed, mask):
    """Optionally let the typed space be part of the next token, not a separate ID."""
    prefix = prompt if mask is None else prompt[:-1]
    ids = torch.tensor([tokenizer.encode(prefix)], device='cuda')
    if ids.size(1) + _LIMIT > model.embeddings.context_length:
        raise ValueError('List exceeds the context length.')
    eod = tokenizer.control_token_ids['<END_OF_DOCUMENT>']
    decoder = GraphDecode(model, ids, eligible=repetition_mask(tokenizer, ids.device), autocast_dtype=amp_dtype(),
                          sampling=Sampling(),
                          generator=torch.Generator(device='cuda').manual_seed(seed), first_token_mask=mask)
    tokens = list(decoder.tokens(_LIMIT, {eod}))
    text = prefix + tokenizer.decode(tokens, skip_control_tokens=True)
    if not text.startswith(prompt):
        raise ValueError('Sampling changed the supplied list prefix.')
    return dict(prompt=prompt, seed=seed, mode='literal' if mask is None else 'healed',
                continuation=text[len(prompt):], eod=tokens[-1] == eod, tokens=tokens)


@torch.inference_mode()
def evaluate(model, tokenizer, final):
    """Test sampled lists and rank the same unseen items under every heading."""
    bank = {label: words.split() for label, words in _BANKS[final].items()}
    items = {word: label for label, words in bank.items() for word in words[2:]}
    space = torch.tensor([tokenizer.vocabulary.get(i, b'').startswith(b' ')
                          for i in range(tokenizer.vocab_size)], device='cuda')
    samples, scores = [], {}
    for label, (first, second, *_) in bank.items():
        prompt = f'{label}:\n- {first}\n- {second}\n- '
        for mask in (None, space):
            for seed in _SEEDS:
                samples.append(_sample(model, tokenizer, prompt, seed, mask))

        # Use canonical BPE for candidate likelihoods. Conditioning on a leading
        # space removes the different space probabilities of the eight prompts.
        stem = prompt[:-1]
        with autocast():
            ids = torch.tensor([tokenizer.encode(stem)], device='cuda')
            logits = model.scores(ids, model.hidden(ids), (0, -1)).float()
            log_space = logits.log_softmax(-1)[space].logsumexp(0).item()
            scores[label] = {}
            for words in batched(items, 12):
                values = _scores(model, tokenizer, 'cuda', stem, [' ' + w + '\n' for w in words])
                scores[label].update((w, v - log_space) for w, v in zip(words, values, strict=True))
    matches = sum(scores[gold][word] > max(scores[k][word] for k in scores if k != gold)
                  for word, gold in items.items())
    return dict(samples=samples, items=items, log_probs=scores, matches=matches)


def main():
    """Save all continuations for independent inspection, never just a best example."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=True)
    meta = saved['metadata']
    step = saved['step'] if saved['kind'] == 'best' else saved['progress']['step']
    split = 'final' if args.final else 'periodic'
    output = args.checkpoint.parent / f'categories-{split}-{step}.json'
    if output.exists():
        raise FileExistsError(output)
    if meta['vocab_size'] != 32768 or sha256(TOKENIZER.read_bytes()).hexdigest() != meta['tokenizer_sha256']:
        raise ValueError('Expected a checkpoint with the matching 32K tokenizer.')
    model = LanguageModel(meta['vocab_size'], checkpoint_config(meta['settings'])).cuda().eval()
    model.load_state_dict(saved['model'])
    result = evaluate(model, Tokenizer.load(TOKENIZER), args.final)
    result.update(checkpoint=str(args.checkpoint), step=step, split=split, tokenizer_sha256=meta['tokenizer_sha256'])
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    with output.open('x') as stream:
        stream.write(payload + '\n')
    print(output, 'matched item to list', result['matches'], '/', len(result['items']))


if __name__ == '__main__':
    main()
