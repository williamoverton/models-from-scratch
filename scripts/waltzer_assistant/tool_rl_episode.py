"""Play recorded tool workflows one decision at a time. Never dispatch a proposal."""

import argparse
import json
from collections import Counter
from pathlib import Path

from assistant_panels import NUMBER
from cf_plan import prefix
from tool_calling.inference import Assistant, ReplySettings
from tool_calling.prepare_data import _sha256


def decisions(case):
    """Return the message offsets where the assistant has to decide what to do."""
    return [i for i, message in enumerate(case['messages']) if message['role'] == 'assistant']


def _answer(actual, target, previous):
    """Allow a literal scalar result, not an arbitrary sentence that happens to mention it."""
    if actual == target:
        return True
    if previous['role'] != 'tool':
        return False
    value = previous['content']
    return (NUMBER.fullmatch(value) is not None and NUMBER.findall(target) == [value]
            and actual.strip().removesuffix('.') == value)


class Episode:
    """A visible transcript and a separate cursor into the recorded environment."""

    def __init__(self, case, start=0):
        self.tools = case['tools']
        self.script = case['messages']
        self.remaining = decisions(case)[start:]
        self.history = self.script[:self.remaining[0]]
        self.steps = []
        self.correct = 0
        self.calls = 0
        self.failure = None

    @property
    def complete(self):
        """A final reply must be correct, not just preceded by valid calls."""
        return self.correct == len(self.remaining)

    @property
    def reward(self):
        """Reserve half the credit for finishing; pay for verified decisions, never tokens."""
        return 0.5 * (self.correct / len(self.remaining) + self.complete)

    def prompt(self, tokenizer):
        """Never serialize future results, reference actions, or any previous THINK block."""
        return prefix(tokenizer, {'tools': self.tools, 'messages': self.history})

    def advance(self, prompt, turn):
        """Reveal only the next observation after the exact proposed call or clarification."""
        self.steps.append((prompt, turn))
        offset = self.remaining[self.correct]
        target = self.script[offset]
        actual = turn.response
        if 'error' in actual:
            self.failure = 'invalid'
        elif 'tool_call' in target:
            if 'tool_call' not in actual:
                self.failure = 'premature_answer'
            elif actual['tool_call']['name'] != target['tool_call']['name']:
                self.failure = 'wrong_tool'
            elif actual['tool_call']['arguments'] != target['tool_call']['arguments']:
                self.failure = 'wrong_arguments'
            else:
                self.calls += 1
        elif 'tool_call' in actual:
            self.failure = 'unneeded_call'
        elif not _answer(actual['content'], target['content'], self.history[-1]):
            self.failure = 'wrong_answer'
        if self.failure:
            return
        self.correct += 1
        self.history.append(actual)
        if not self.complete:
            self.history.append(self.script[offset + 1])

    def summary(self):
        """Keep successful calls, completed work and THINK closure separately observable."""
        return {'reward': self.reward, 'solved': int(self.complete), 'first_correct': int(self.correct > 0),
                'correct_calls': self.calls, 'decisions': len(self.steps),
                'think_started': sum(bool(t.visible_start or t.planning) for _, t in self.steps),
                'think_closed': sum(bool(t.visible_start) for _, t in self.steps),
                'think_empty': sum(t.visible_start == 2 for _, t in self.steps),
                # Only the verified prefix of this trajectory contains correct decisions.
                'think_correct': sum(bool(t.visible_start) and i < self.correct
                                     for i, (_, t) in enumerate(self.steps)),
                'sampled_tokens': sum(len(t.tokens) for _, t in self.steps)}


def play(assistant, case, start, seed, *, training=False):
    """Sample a full trajectory, or the remaining task from a supplied training state."""
    path = Episode(case, start)
    while not path.failure and not path.complete:
        prompt = path.prompt(assistant.tokenizer)
        if len(prompt) > assistant.model.embeddings.context_length:
            path.failure = 'no_context'
            break
        # Train on the whole legal distribution. At evaluation use the actual chat sampler.
        draw = seed + path.correct
        settings = (ReplySettings(seed=draw, temperature=1., top_k=assistant.tokenizer.vocab_size,
                                  top_p=1., repetition_penalty=1., phrase_penalty=0.)
                    if training else ReplySettings(seed=draw))
        path.advance(prompt, assistant.sample_turn(prompt, path.tools, settings))
    return path


def split_rows(course, name, tokenizer_sha256):
    """Read only the split requested and verify its frozen identity and length."""
    manifest = json.loads((course / 'manifest.json').read_bytes())
    path = course / f'{name}.jsonl'
    info = manifest['splits'][name]
    if (manifest['format'] != 'waltzer-tool-rl-1' or manifest['tokenizer'] != tokenizer_sha256
            or _sha256(path) != info['sha256']):
        raise ValueError(f'Changed course, tokenizer or {path}')
    with path.open('rb') as stream:
        rows = list(map(json.loads, stream))
    if len(rows) != info['rows']:
        raise ValueError(f'Incomplete split: {name}')
    return rows


def evaluate(assistant, cases, *, details=None, stop=None):
    """Use the same random streams under both menu orders and a missing-service intervention."""
    scores = Counter()
    for i, case in enumerate(cases):
        if stop is not None and stop.is_set():
            return {}
        seed = 120000 + 100 * i
        tools = case['tools']
        original = play(assistant, case, 0, seed)
        scores.update(original.summary())
        scores['tasks'] += 1
        if original.failure:
            scores[original.failure] += 1
        scores[case['cue'] + '_tasks'] += 1
        scores[case['cue'] + '_first'] += int(original.correct > 0)
        if sum('tool_call' in m for m in case['messages']) > 1:
            scores['chains'] += 1
            scores['chains_solved'] += original.complete
        paths = {'original': original}
        missing = None
        if len(tools) > 1:
            reverse = play(assistant, {**case, 'tools': tools[::-1]}, 0, seed)
            paths['reversed'] = reverse
            scores['order_pairs'] += 1
            scores['both_orders'] += original.complete and reverse.complete
            scores['both_first'] += min(original.correct, reverse.correct) > 0
            # Only intervene before an immediate call. A clarification is a different task.
            if 'tool_call' in case['messages'][1]:
                name = case['messages'][1]['tool_call']['name']
                menu = [t for t in tools if t['name'] != name]
                prompt = prefix(assistant.tokenizer, {'tools': menu, 'messages': case['messages'][:1]})
                turn = assistant.sample_turn(prompt, menu, ReplySettings(seed=seed))
                missing = turn.response
                scores['removed'] += 1
                scores['removed_attempts'] += turn.called
                scores['removed_invalid'] += 'error' in missing
        if details is not None:
            record = {'id': case['id'], 'schema': case['schema'], 'task': case['task'], 'removed': missing}
            for name, path in paths.items():
                record[name] = {**path.summary(), 'failure': path.failure,
                                'responses': [t.response for _, t in path.steps]}
            details.append(record)
    return {f'dev_{key}': value for key, value in scores.items()}


def report(checkpoint, course, output, rows, panel):
    """Write a paired development report for a frozen checkpoint, without updating it."""
    if output.exists() or not checkpoint.match('step-*.pt'):
        raise ValueError('Choose an immutable step-N.pt checkpoint and a new report file')
    tokenizer = _sha256(checkpoint.parents[1] / 'base/tokenizer.json')
    cases = split_rows(course, panel, tokenizer)
    if rows is not None and not 1 <= rows <= len(cases):
        raise ValueError(f'Choose between 1 and {len(cases)} development tasks')
    details = []
    summary = evaluate(Assistant.from_checkpoint(checkpoint), cases[:rows], details=details)
    result = {'checkpoint': _sha256(checkpoint), 'course': _sha256(course / 'manifest.json'),
              'panel': panel, 'summary': summary, 'tasks': details}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(output, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('course', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--panel', choices=('validation', 'chains'), default='validation')
    parser.add_argument('--rows', type=int, help='First N development records (default: all)')
    report(**vars(parser.parse_args()))
