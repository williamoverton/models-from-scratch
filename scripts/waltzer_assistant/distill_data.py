"""Neutral dialogue seeds and frozen student batches for the LFM3 experiment."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import distill_eval
import focus_panel
import numpy as np
import torch
from cf_plan import _checked, _key, completion, lesson, operation, prefix
from distill_alignment import Events
from distill_lfm import REPO, REVISION, SOURCE, WEIGHTS
from tool_calling.prepare_data import _sha256

MAX_LENGTH = 384
CACHE_FORMAT = 'waltzer-csd-3'
TEACHER = {'teacher': REPO, 'revision': REVISION, 'implementation': SOURCE, 'weights': WEIGHTS}


def exclusions(lab, tokenizer):
    """Keep old reserved histories and all new development turns out of both training streams."""
    return focus_panel.held_out(lab) | distill_eval.held_out(tokenizer)


def exclusion_hash(keys):
    """Bind the exact set of disallowed tokenized prompts, independent of set iteration order."""
    return sha256(b''.join(sorted(keys))).hexdigest()


def read_seeds(path: Path, digest):
    """Validate complete conversations, hashing the exact bytes consumed, not a separate file read."""
    seen = set()
    with path.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            row = json.loads(line)
            if (set(row) - {'plan', 'checked'} != {'id', 'family', 'messages', 'answer'}
                    or not isinstance(row.get('checked', False), bool)):
                raise ValueError(f'Unexpected seed fields on line {number}')
            messages = row['messages']
            fields = (row['id'], row['family'], row['answer'], row.get('plan', 'direct'))
            if (not all(isinstance(s, str) and s.strip() for s in fields) or row['id'] in seen
                    or not isinstance(messages, list) or not len(messages) % 2
                    or any(set(m) != {'role', 'content'} or m['role'] != ('user', 'assistant')[i % 2]
                           or not isinstance(m['content'], str) or not m['content'].strip()
                           for i, m in enumerate(messages))):
                raise ValueError(f'Invalid or duplicate seed on line {number}')
            seen.add(row['id'])
            yield row


@dataclass(frozen=True)
class StudentTurn:
    """Prompt is input only; work gets CE; reply including stop gets both objectives."""

    prompt: list[int]
    work: list[int]
    reply: list[int]


def encode(tokenizer, row, excluded) -> StudentTurn | None:
    """Reject held-out prefixes and oversized examples instead of cutting a conversation."""
    case = {'tools': [], 'messages': row['messages'], 'task': row['id'],
            'target': {'role': 'assistant', 'content': row['answer']}}
    prompt = prefix(tokenizer, case)
    if 'plan' in row:
        # Keep the existing subtotal notation. Do not copy a teacher's free-form scratchpad.
        match = re.fullmatch(r'(\d+)([+-]\d+)=(\d+);(\d+)([+-]\d+)', row['plan'])
        if not match:
            raise ValueError(f'Expected a subtotal operation: {row["id"]}')
        start, first, mid, carried, last = map(int, match.groups())
        values = re.findall(r'[+-]?\d+', row['answer'].replace('−', '-'))
        if start + first != mid or carried != mid or not values or int(values[-1]) != mid + last:
            raise ValueError(f'Inconsistent subtotal or answer: {row["id"]}')
        work = operation(tokenizer, row)
    else:
        work = []
    reply = completion(tokenizer, case['target'])
    if len(prompt) + len(work) + len(reply) > MAX_LENGTH:
        return None
    # A prepended exchange must not disguise a held-out question or dialogue.
    user, assistant = (tokenizer.control_token_ids[tag] for tag in ('<USER>', '<ASSISTANT>'))
    starts = []
    for i, token in enumerate(prompt):
        if token == user:
            starts.append(i)
        elif token == assistant and any(_key(prompt[start:i + 1]) in excluded for start in starts):
            return None
    _checked(tokenizer, case, work + reply)
    return StudentTurn(prompt, work, reply)


def pack(examples: list[tuple[dict, StudentTurn, Events]]) -> dict:
    """Bind each event to the shifted, unpadded target order used by model.scores."""
    cursor = 0
    rows, ends, options, weights, trust = [], [], [], [], []
    for row, turn, events in examples:
        rows.append(lesson(turn.prompt, turn.work + turn.reply))
        end = events.student.cumsum() - 1
        if end[-1] != len(turn.reply) - 1 or not np.array_equal(np.asarray(turn.reply)[end], events.ids[:, 0]):
            raise ValueError(f'Event binding failed for {row["id"]}')
        offset = cursor + len(turn.work)
        ends.append(np.stack((end + 1 - events.student + offset, end + offset)))
        cursor = offset + len(turn.reply)
        options.append(events.ids)
        weights.append(events.mass)
        # Free-form references have valid paraphrases. Protect checked answers
        # and every turn boundary when LFM3 preferred to say something else.
        confidence = events.agreement.copy()
        if not row.get('checked'):
            confidence[:-1] = 1.
        trust.append(confidence)
    return {'seeds': [r['id'] for r, _, _ in examples], 'rows': rows,
            'ranges': torch.from_numpy(np.concatenate(ends, axis=1)),
            'ids': torch.from_numpy(np.concatenate(options)), 'mass': torch.from_numpy(np.concatenate(weights)),
            'trust': torch.from_numpy(np.concatenate(trust))}


def verify_parts(directory, manifest):
    """Never recover from, or train on, a changed score shard."""
    for i, part in enumerate(manifest['parts']):
        if _sha256(directory / f'part-{i:05d}.pt') != part['sha256']:
            raise ValueError(f'Teacher shard {i} has changed')


def open_cache(directory, lab, tokenizer, excluded):
    """Check every input before allocating training weights or advancing a run."""
    path = directory / 'manifest.json'
    manifest = json.loads(path.read_bytes())
    source = manifest['source']
    if (source['format'] != CACHE_FORMAT or any(source[key] != value for key, value in TEACHER.items())
            or source['tokenizer'] != _sha256(lab / 'base/tokenizer.json')
            or source['excluded'] != exclusion_hash(excluded) or '<THINK>' not in tokenizer.control_token_ids
            or sum(p['rows'] for p in manifest['parts']) != source['rows']):
        raise ValueError('Incomplete or incompatible teacher cache')
    verify_parts(directory, manifest)
    return manifest, _sha256(path)
