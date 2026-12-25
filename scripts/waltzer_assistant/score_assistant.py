"""Evaluate one frozen assistant without dispatching any proposed action.

uv run --locked python scripts/waltzer_assistant/score_assistant.py "$lab" "$lab/reason/step-16000.pt"
Use --final only after model selection. Reports include each generated short reply.
"""

import argparse
import json
import re
from collections import defaultdict
from hashlib import sha256
from itertools import batched
from pathlib import Path
from time import monotonic

import torch
from assess import _call_scores
from assistant_panels import NUMBER, panels, v3_cases
from model_tokenizer import Tokenizer
from shared.precision import autocast
from tool_calling.batching import IGNORE_TARGET, Record, pack_batch
from tool_calling.framing import format_prefix, format_record
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase
from tool_calling.training import _base_model
from torch.nn.utils.rnn import pad_sequence
from word_boundaries import spaced_case


def load(lab, path):
    """Load only weights for evaluation, leaving Adam's arrays mapped on disk."""
    base = ToolBase.load(lab / 'base')
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    if _sha256(base.directory / 'tokenizer.json') != base.tokenizer_sha256:
        raise ValueError('Tokenizer mismatch')
    device = torch.device('cuda', torch.cuda.current_device())
    model = _base_model(base, device)
    state = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    if (state['identity']['base'] != _sha256(base.directory / 'model.safetensors')
            or state['identity']['tokenizer'] != base.tokenizer_sha256):
        raise ValueError('Assistant checkpoint belongs to another base')
    model.load_state_dict(state['model'])
    return model.eval(), tokenizer


def call_scores(model, tokenizer, requests):
    """Exact greedy prefixes need only one forward pass. Never score after a wrong prefix as free decoding."""
    control = tokenizer.control_token_ids
    records = []
    for case in requests:
        first = next(i for i, m in enumerate(case['messages']) if 'tool_call' in m)
        encoded = format_record(tokenizer, {**case, 'messages': case['messages'][:first + 1]})
        if first > 1:
            # Previous assistant questions are provided history, not part of the predicted call.
            start = encoded['tokens'].index(control['<TOOL_CALL>'])
            encoded['loss_mask'][:start] = [False] * start
        # Stop at EXECUTE, without a synthetic end-of-document after the call.
        records.append(Record(torch.tensor(encoded['tokens'][:-1]), torch.tensor(encoded['loss_mask'][:-1]), 'call'))
    results = [None] * len(records)
    order = sorted(range(len(records)), key=lambda i: len(records[i].tokens))
    for group in batched(order, 10):
        inputs, targets = pack_batch([records[i] for i in group], torch.device('cuda'))
        mask = targets != IGNORE_TARGET
        truth = targets[mask]
        logits = model.scores(inputs, model.hidden(inputs), mask)
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError('Non-finite call logits')
        logits[:, control['<ASSISTANT>']] = -torch.inf
        guesses = logits.argmax(-1).tolist()
        actual = truth.tolist()
        start = 0
        for i, n in zip(group, mask.sum(1).tolist(), strict=True):
            end = start + n
            results[i] = _call_scores(actual[start:end], guesses[start:end], control)
            start = end
    return results


def answers(model, tokenizer, histories, budget=64):
    """Generate the next reply without filtering options, fixing casing or forcing a stop."""
    ids = tokenizer.control_token_ids
    call = ids['<TOOL_CALL>']
    eod = ids['<END_OF_DOCUMENT>']
    prefixes = [format_prefix(tokenizer, x) for x in histories]
    results = [None] * len(prefixes)
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    for batch in batched(order, 24):
        rows = [torch.tensor(prefixes[i]) for i in batch]
        tokens = pad_sequence(rows, batch_first=True).to('cuda')
        sizes = torch.tensor([len(x) for x in rows], device='cuda')
        active = list(batch)
        generated = {i: [] for i in batch}
        limit = min(budget, model.embeddings.context_length + 1 - tokens.size(1))
        for _ in range(limit):
            indices = torch.arange(len(active), device='cuda')
            logits = model.scores(tokens, model.hidden(tokens), (indices, sizes - 1))
            winners = logits.argmax(1).masked_fill(~torch.isfinite(logits).all(1), -1)
            keep = []
            for j, choice in enumerate(winners.tolist()):
                if choice < 0:
                    raise FloatingPointError('Non-finite answer logits')
                i = active[j]
                if choice not in tokenizer.vocabulary:
                    results[i] = {'text': tokenizer.decode(generated[i]), 'stop': choice == eod,
                                  'called': not generated[i] and choice == call}
                else:
                    generated[i].append(choice)
                    keep.append(j)
            if not keep:
                active = []
                break
            tokens = torch.nn.functional.pad(tokens, (0, 1))
            tokens[indices, sizes] = winners
            if len(keep) != len(active):
                active = [active[j] for j in keep]
                select = torch.tensor(keep, device='cuda')
                tokens, sizes = tokens[select], sizes[select]
            sizes += 1
        for i in active:
            results[i] = {'text': tokenizer.decode(generated[i]), 'stop': False, 'called': False}
    return results


def _words(text):
    """Accept a short answer differing only in case, spacing or final punctuation."""
    return ' '.join(text.lower().split()).rstrip('.!?')


def short_scores(model, tokenizer, examples):
    """Use the model's own first reply for dialogue, and the supplied result for tool follow-ups."""
    rows, histories, calls, firsts = [], [], {}, {}
    for i, (group, case) in enumerate(examples):
        meta = case['execution']
        messages = case['messages']
        last = messages[-1]['content']
        rows.append({'group': group, 'pair': meta.get('pair_id'), 'answer': last, 'index': i})
        histories.append({**case, 'messages': messages[:-1]})
        if 'tool_call' in messages[1]:
            calls[i] = case
        elif len(messages) > 2:
            firsts[i] = {**case, 'messages': messages[:1]}
    for i, result in zip(firsts, answers(model, tokenizer, firsts.values()), strict=True):
        rows[i]['first'] = result['text']
        rows[i]['first_ok'] = result['stop'] and _words(result['text']) == _words(histories[i]['messages'][1]['content'])
        histories[i]['messages'][1] = {'role': 'assistant', 'content': result['text']}
    for i, score in zip(calls, call_scores(model, tokenizer, calls.values()), strict=True):
        rows[i].update(score)
    for row, (_, case), answer in zip(rows, examples, answers(model, tokenizer, histories), strict=True):
        expected = row['answer']
        text = answer['text']
        clean = answer['stop']
        references = case['execution'].get('references', [expected])
        row.update(answer)
        row['strict'] = clean and text in references
        row['meaning'] = clean and any(_words(text) == _words(ref) for ref in references)
        group = row['group']
        if group in ('boolq', 'literal-upper', 'literal-order', 'transfer-yes_no'):
            row['valid'] = clean and text in ('YES', 'NO')
        if group in ('span', 'missing'):
            row['abstain'] = clean and _words(text) == 'unknown'
        if 'call_exact' in row:
            supplied = case['messages'][2]['content']
            if NUMBER.fullmatch(supplied):
                row['value'] = clean and NUMBER.findall(text) == [supplied]
            row['ok'] = row['call_exact']
            row['end_to_end'] = row['ok'] and row.get('value', row['meaning'])
        else:
            row['false_call'] = answer['called']
            if group == 'clarify':
                keys = set(case['tools'][0]['parameters'])
                row['requested_key'] = clean and '?' in text and keys.intersection(re.findall(r'\w+', text.lower())) == (
                    keys.intersection(re.findall(r'\w+', expected.lower())))
            row['ok'] = row.get('requested_key', row['strict'] if 'valid' in row else row['meaning']) and row.get('first_ok', True)
    return rows


def reference_scores(model, tokenizer, *, spaced):
    """Change only the menu order or tool result, never a tool implementation."""
    original = {}
    reversals = {}
    supplied = {}
    for group, index, case in v3_cases():
        if spaced:
            case = spaced_case(case)
        if group == 'v3':
            original[index] = case
        elif group == 'reversed':
            reversals[index] = case
        else:
            supplied[index, group] = case
    requests = {**original, **{i: c for (i, g), c in supplied.items() if g == 'value'}}
    results = dict(zip(requests, call_scores(model, tokenizer, requests.values()), strict=True))
    reverse = dict(zip(reversals, call_scores(model, tokenizer, reversals.values()), strict=True))
    rows = []
    for i, case in original.items():
        score = results[i]
        row = {'index': i, 'group': 'v3', 'schema': case['execution']['schema_id'],
               'task': case['execution']['task_id'], 'tools': len(case['tools']), **score}
        if i in reverse:
            row['reverse'] = reverse[i]['call_exact']
            row['both_orders'] = score['call_exact'] and row['reverse']
            row['name_both'] = score['name_exact'] and reverse[i]['name_exact']
        rows.append(row)
    prompts = [{**c, 'messages': c['messages'][:3]} for c in supplied.values()]
    for key, reply in zip(supplied, answers(model, tokenizer, prompts), strict=True):
        i, variant = key
        expected = supplied[key]['messages'][2]['content']
        passed = reply['stop'] and NUMBER.findall(reply['text']) == [expected]
        rows.append({'group': 'result', 'index': i, 'pair': i, 'variant': variant, 'answer': expected,
                     'ok': passed, 'end_to_end': passed and results[i]['call_exact'], **reply})
    return rows


def summarize(rows):
    """Count clean answers and strict pairs. Never average rates across unlike tasks."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    summary = {}
    for group, items in groups.items():
        metrics = {'n': len(items)}
        for key in sorted({k for row in items for k, v in row.items() if type(v) is bool}):
            values = [row[key] for row in items if key in row]
            metrics[key] = [sum(values), len(values)]
        pairs = defaultdict(list)
        for row in items:
            if row.get('pair') is not None:
                pairs[row['pair']].append(row)
        if pairs:
            if any(len(pair) != 2 for pair in pairs.values()):
                raise ValueError(f'Incomplete pair in {group}')
            for key in ('ok', 'end_to_end'):
                if all(key in r for r in items):
                    metrics[key + '_pairs'] = [sum(all(r[key] for r in p) for p in pairs.values()), len(pairs)]
        summary[group] = metrics
    return summary


@torch.inference_mode()
def evaluate(lab, path, split, *, spaced):
    """Record every observation and a digest of the input panel alongside the immutable snapshot."""
    start = monotonic()
    output = path.with_name(f'{split}-{path.stem}.json')
    if output.exists() or path.name == 'latest.pt':
        raise ValueError('Score a distinct immutable snapshot, once per split')
    model, tokenizer = load(lab, path)
    examples = list(panels(lab, split))
    digest = sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()
    if spaced:
        examples = [(name, spaced_case(case)) for name, case in examples]
    with autocast():
        rows = short_scores(model, tokenizer, examples)
        if split == 'validation':
            rows.extend(reference_scores(model, tokenizer, spaced=spaced))
    report = {'sha256': _sha256(path), 'panel': digest, 'spaced': spaced,
              'summary': summarize(rows), 'rows': rows}
    with output.open('x') as f:
        json.dump(report, f, allow_nan=False)
    print('SCORED', output, round(monotonic() - start, 1), 'seconds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--spaced', action='store_true', help='Use the word_boundaries.py wire format')
    args = parser.parse_args()
    evaluate(args.lab, args.checkpoint, 'confirmation' if args.final else 'validation', spaced=args.spaced)
