"""Generate complete inert turns for counterfactual evaluation and on-policy sampling."""

from itertools import batched

import torch
from cf_plan import prefix
from shared.precision import autocast
from tool_calling.turn import Turn, mask_runtime_tokens
from torch.nn.utils.rnn import pad_sequence


@torch.inference_mode()
def generate(model, tokenizer, prompts, menus, *, sample=False, limit=64, batch_size=32):
    """Right-pad histories, reading each next-token score at the last real position."""
    turns = [Turn(tokenizer, menu, spaced=True) for menu in menus]
    context = model.embeddings.context_length
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    if not 0 < limit or any(len(p) > context for p in prompts):
        raise ValueError('No room for an assistant turn')
    for batch in batched(order, batch_size):
        active = list(batch)
        initial = pad_sequence([torch.tensor(prompts[i]) for i in batch], batch_first=True)
        width = initial.size(1)
        # Keep one token buffer per batch; shrink the active set when a turn ends.
        tokens = torch.zeros((len(batch), min(context, width + limit)), device='cuda', dtype=torch.long)
        tokens[:, :width] = initial.to('cuda')
        sizes = torch.tensor([len(prompts[i]) for i in batch], device='cuda')
        with autocast():
            for step in range(limit):
                rows = torch.arange(len(active), device='cuda')
                inputs = tokens[:, :width + step]
                logits = model.scores(inputs, model.hidden(inputs), (rows, sizes - 1))
                finite = torch.isfinite(logits).all(1)
                mask_runtime_tokens(logits, tokenizer.control_token_ids)
                if sample:
                    choices = torch.multinomial(logits.float().softmax(-1), 1).squeeze(1)
                else:
                    choices = logits.argmax(-1)
                keep = []
                for slot, token in enumerate(choices.masked_fill(~finite, -1).tolist()):
                    if token < 0:
                        raise FloatingPointError('Non-finite policy logits')
                    i = active[slot]
                    turn = turns[i]
                    turn.accept(token)
                    if turn.response is None:
                        if step + 1 == limit or len(prompts[i]) + step == context:
                            turn.fail('incomplete turn at token limit')
                        else:
                            keep.append(slot)
                if not keep:
                    break
                if len(keep) != len(active):
                    active = [active[j] for j in keep]
                    select = torch.tensor(keep, device='cuda')
                    tokens = tokens.index_select(0, select)
                    sizes = sizes.index_select(0, select)
                    choices = choices.index_select(0, select)
                tokens[rows[:len(active)], sizes] = choices
                sizes.add_(1)
    return turns


def predict(model, tokenizer, cases, **options):
    """Generate without passing targets, labels or reference operations to the model."""
    prompts = [prefix(tokenizer, case) for case in cases]
    return generate(model, tokenizer, prompts, [case['tools'] for case in cases], **options)


def outcome(case, turn):
    """Binary verifier: only a stopped literal reply or the entire declared action earns credit."""
    return turn.response == case['target']


def observation(case, turn):
    """Record the public response and how it was produced, not the private operation text."""
    target = case['target']
    actual = turn.response
    row = {'task': case['task'], 'pair': case.get('pair'), 'target': target, 'reply': actual,
           'ok': outcome(case, turn), 'valid': 'error' not in actual, 'called': turn.called,
           'planned': bool(turn.visible_start), 'tokens': len(turn.tokens), 'overhead': turn.visible_start}
    if 'tool_call' in target:
        call = actual.get('tool_call', {})
        row['name'] = call.get('name') == target['tool_call']['name']
        row['arguments'] = call.get('arguments') == target['tool_call']['arguments']
    else:
        row['unnecessary'] = turn.called
        if target['content'] in ('YES', 'NO'):
            row['literal'] = actual.get('content') in ('YES', 'NO')
    return row
