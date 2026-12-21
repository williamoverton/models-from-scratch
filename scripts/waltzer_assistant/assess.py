"""Compare assistant learning without dispatching any predicted tool calls."""

from collections import defaultdict
from math import log
import json
from pathlib import Path
import re

import torch
from torch.nn.utils.rnn import pad_sequence

from shared.precision import autocast
from tool_calling.batching import IGNORE_TARGET, pack_batch
from tool_calling.framing import format_prefix, format_record
from tool_calling.validation import stage_masks, token_losses


def _greedy_answers(model, tokenizer, cases):
    """Generate from supplied results or user turns. Right padding never enters a real prefix."""
    prefixes = [format_prefix(tokenizer, {**case, 'messages': case['messages'][:-1]}) for case in cases]
    controls = tokenizer.control_token_ids
    stops = {controls['<END_OF_DOCUMENT>'], controls['<EXECUTE>']}
    budget = 48
    result = [None] * len(cases)
    order = sorted(range(len(cases)), key=lambda i: len(prefixes[i]))
    for start in range(0, len(order), 16):
        indices = order[start:start + 16]
        rows = [torch.tensor(prefixes[i], device='cuda') for i in indices]
        sizes = torch.tensor(list(map(len, rows)), device='cuda')
        batch = pad_sequence(rows, batch_first=True)
        row = torch.arange(len(rows), device='cuda')
        limit = min(budget, model.embeddings.context_length - batch.size(1) + 1)
        generated = []
        finished = torch.zeros(len(rows), dtype=torch.bool, device='cuda')
        for offset in range(limit):
            logits = model.scores(batch, model.hidden(batch), (row, sizes + offset - 1)).float()
            finite = logits.isfinite().all(1)
            logits[:, controls['<ASSISTANT>']] = -torch.inf
            token = logits.argmax(1).masked_fill(~finite, -1)
            generated.append(token)
            finished |= (token == controls['<END_OF_DOCUMENT>']) | (token == controls['<EXECUTE>'])
            if offset % 8 == 7 and finished.all().item():
                break
            batch = torch.nn.functional.pad(batch, (0, 1))
            batch[row, sizes + offset] = token.clamp_min(0)
        for index, ids in zip(indices, torch.stack(generated, dim=1).tolist(), strict=True):
            end = next((j for j, token in enumerate(ids) if token in stops), len(ids))
            if -1 in ids[:end]:
                raise FloatingPointError('Non-finite assistant generation logits')
            clean = (end < len(ids) and ids[end] == controls['<END_OF_DOCUMENT>']
                     and all(token in tokenizer.vocabulary for token in ids[:end]))
            result[index] = (tokenizer.decode(ids[:end]), clean)
    return result


def _contains(text, value):
    """Avoid counting a 7 in 17 or an entity embedded in another name."""
    return re.search(r'(?<!\w)' + re.escape(value) + r'(?!\w)', text, re.IGNORECASE) is not None


def _call_scores(tokens, predicted, control):
    """Exact greedy prefixes can be checked in parallel against the reference path."""
    call = control['<TOOL_CALL>']
    stop = tokens.index(control['<EXECUTE>'])
    boundary = next(i for i, t in enumerate(tokens) if t in (control['<DELIMETER>'], control['<EXECUTE>']))
    scores = {
        'call_started': predicted[0] == call,
        'name_exact': predicted[:boundary] == tokens[:boundary]
                      and predicted[boundary] in (control['<DELIMETER>'], control['<EXECUTE>']),
        'call_exact': predicted[:stop + 1] == tokens[:stop + 1],
    }
    # The reference name is supplied here. Require the delimiters, argument order and stop too.
    if boundary < stop:
        scores['arguments_given_name'] = predicted[boundary:stop + 1] == tokens[boundary:stop + 1]
    return scores


def _group(case):
    """Separate controlled actions, ordinary QA, and held-out bundled tool schemas."""
    schema = case['execution']['schema_id']
    if schema.startswith(('probe/', 'stack-exchange/')):
        return schema
    return 'multi-tool' if len(case['tools']) > 1 else 'single-tool'


def _summarize(rows):
    """Report counts with explicit denominators; a missing call is not a failed direct answer."""
    metrics = {}
    for group in sorted({row['group'] for row in rows}):
        selected = [row for row in rows if row['group'] == group]
        summary = {'rows': len(selected)}
        # Include the cost of predicting control markers, but normalize by ordinary payload bytes.
        summary['bits_per_byte'] = (sum(row['loss']['overall'][0] for row in selected)
                                    / (log(2) * sum(row['payload_bytes'] for row in selected)))
        for key in ('overall', 'call', 'name', 'arguments', 'answer'):
            losses = [row['loss'][key] for row in selected if key in row['loss']]
            if losses:
                summary[key + '_nll'] = sum(total for total, _ in losses) / sum(n for _, n in losses)
        for key in ('call_started', 'name_exact', 'arguments_given_name', 'call_exact', 'false_call', 'clean_stop',
                    'answer_exact', 'values_correct', 'grounded', 'end_to_end'):
            values = [row[key] for row in selected if key in row]
            if values:
                summary[key] = [sum(values), len(values)]
        pairs = defaultdict(list)
        for row in selected:
            if row.get('pair_id') is not None and 'values_correct' in row:
                pairs[row['pair_id']].append(row['values_correct'])
        if pairs:
            if not all(len(pair) == 2 for pair in pairs.values()):
                raise ValueError('Incomplete result pair')
            summary['both_results_correct'] = [sum(all(pair) for pair in pairs.values()), len(pairs)]
        metrics[group] = summary
    return metrics


@torch.inference_mode()
def evaluate(model, tokenizer, records, structured_path: Path, *, generate: bool):
    """Score assistant-only labels and a separate free-running, counterfactual check."""
    cases = [json.loads(line) for line in structured_path.read_text().splitlines()]
    if len(records) != len(cases):
        raise ValueError('Different numbers of encoded and structured interactions')
    control = tokenizer.control_token_ids
    rows = []
    probes = []
    was_training = model.training
    model.eval()
    try:
        with autocast():
            for start in range(0, len(cases), 6):
                batch = records[start:start + 6]
                inputs, targets = pack_batch(batch, torch.device('cuda'))
                keep = targets != IGNORE_TARGET
                # Project only supervised states; full 64K logits over padding would dominate memory.
                logits = model.scores(inputs, model.hidden(inputs), keep)
                losses = token_losses(logits.unsqueeze(0), targets[keep].unsqueeze(0), 'none')
                if not torch.isfinite(losses).all().item():
                    raise FloatingPointError('Non-finite validation loss')
                logits[:, control['<ASSISTANT>']] = -torch.inf
                predictions = logits.argmax(-1).tolist()
                del logits
                stages = {'overall': keep, **stage_masks(targets, tokenizer)}
                per_token = torch.zeros_like(targets, dtype=losses.dtype).masked_scatter_(keep, losses)
                measures = torch.stack([torch.stack(((per_token * mask).sum(1), mask.sum(1)), 1)
                                        for mask in stages.values()], 1).tolist()
                offset = 0
                for j, record in enumerate(batch):
                    index = start + j
                    case = cases[index]
                    framed = format_record(tokenizer, case)
                    if framed['tokens'] != record.tokens.tolist() or framed['loss_mask'] != record.mask.tolist():
                        raise ValueError(f'Interaction {index} does not match the encoded record')
                    expected = record.tokens[record.mask].tolist()
                    predicted = predictions[offset:offset + len(expected)]
                    offset += len(expected)
                    row = {'index': index, 'group': _group(case), 'schema': record.schema_id,
                           'payload_bytes': sum(len(tokenizer.vocabulary.get(t, b'')) for t in expected),
                           'loss': {key: pair for key, pair in zip(stages, measures[j], strict=True) if pair[1]}}
                    # Later assistant turns receive the reference history. Only the first call
                    # is a decision from the original prompt, without a supplied earlier action.
                    if expected[0] == control['<TOOL_CALL>']:
                        row.update(_call_scores(expected, predicted, control))
                    elif control['<TOOL_CALL>'] not in expected:
                        row['false_call'] = predicted[0] == control['<TOOL_CALL>']
                    if row['group'].startswith('probe/'):
                        probes.append(index)
                    rows.append(row)
            if generate:
                answers = _greedy_answers(model, tokenizer, [cases[i] for i in probes])
                for index, (text, clean) in zip(probes, answers, strict=True):
                    case = cases[index]
                    meta = case['execution']
                    reference = case['messages'][-1]['content']
                    row = rows[index]
                    row.update(text=text, reference=reference, clean_stop=clean, pair_id=meta['pair_id'],
                               novel_alias=meta['novel_alias'], task=meta['task_id'],
                               answer_exact=clean and text == reference)
                    if meta['required']:
                        row['values_correct'] = (clean and all(_contains(text, v) for v in meta['required'])
                                                 and not any(_contains(text, v) for v in meta['forbidden']))
                    if 'call_exact' in row:
                        # Require the unit and station too: a copied number alone isn't a grounded reply.
                        measurement = case['messages'][-2]['content'].split(': ', 1)[1]
                        station = case['messages'][1]['tool_call']['arguments'][0]
                        row['grounded'] = (row['values_correct'] and _contains(text, measurement)
                                           and _contains(text, station))
                        row['end_to_end'] = row['call_exact'] and row['grounded']
    finally:
        model.train(was_training)
    return {'summary': _summarize(rows), 'rows': rows}
