"""Generate matched direct, worked and calculator-assisted arithmetic supervision."""

from operator import add, floordiv, mul, sub
from random import Random

from foundation_data import turns
from operation_stories import group

_OPERATORS = {
    '+': (add, ('two_term_sum', 'combine_amounts'), ('a', 'b'),
          ('Compute the sum of a and b.', 'Add a to b to find the total.')),
    '-': (sub, ('find_difference', 'subtract_values'), ('start', 'amount'),
          ('Take amount away from start.', 'Subtract amount from start and return the difference.')),
    '*': (mul, ('scale_values', 'multiply_values'), ('quantity', 'size'),
          ('Find the product of quantity and size.', 'Multiply quantity by size.')),
    '/': (floordiv, ('divide_values', 'per_group'), ('whole', 'parts'),
          ('Compute whole divided by parts.', 'Split whole into parts and find the share of each.')),
}
_DIGITS = ('Give only the number.', 'Just the answer in digits.', 'Reply with a number only.',
           'Respond with digits only.', 'Just the number please.', 'Number only.')
_WORKED = ('Write one equation with the answer.', 'Show your calculation in one line.',
           'Give a single equation including the result.')
_USE = ('Use a calculator for this.', 'Please use a tool.', 'Use a math tool.', 'Call a tool to work this out.')


def _symbolic(rng, example):
    """Vary number range and typography independently of the required output format."""
    _, op, a, b = example
    if op in ('+', '-'):
        limit = rng.choice((10, 20, 29, 99, 99, 999))
        a, b = rng.randrange(limit + 1), rng.randrange(limit + 1)
        if op == '-' and b > a:
            a, b = b, a
    else:
        b = rng.randint(2, 12)
        a = rng.randint(1, rng.choice((10, 12, 20, 99)))
        if op == '/':
            a *= b
    expr = rng.choice(('{} {} {}', '({} {} {})', '( {} {} {} )', '{}{}{}')).format(a, op, b)
    text = rng.choice(('What is {}?', 'Calculate {}.', 'Solve {}.', 'Work out {}.', '{} = ?')).format(expr)
    return text, op, a, b


def _tool_request(rng, sentence, op, a, b, answer):
    """Provide a changing menu with named or opaque handles and ordered arguments."""
    labels = rng.sample(('poplar', 'acorn', 'wheat', 'silver', 'prism', 'cove', 'lagoon', 'dune'), 4)
    opaque = rng.random() < .45
    tools = []
    for (operator, (_, names, keys, meanings)), alias in zip(_OPERATORS.items(), labels, strict=True):
        name = alias if opaque else rng.choice(names)
        fields = list(keys)
        if rng.randrange(4) == 0:
            fields.reverse()
        tools.append({'name': name, 'parameters': fields, 'description': rng.choice(meanings)})
        if op == operator:
            values = {keys[0]: str(a), keys[1]: str(b)}
            call = {'name': name, 'arguments': [values[key] for key in fields]}
    rng.shuffle(tools)
    prompt = f'{rng.choice(_USE)} {sentence} {rng.choice(_DIGITS)}'
    return {'tools': tools, 'messages': [
        {'role': 'user', 'content': prompt}, {'role': 'assistant', 'tool_call': call},
        {'role': 'tool', 'content': answer}, {'role': 'assistant', 'content': answer}],
        'execution': {'schema_id': 'calculator', 'task_id': op}}


def paired(index):
    """Match each problem and result across digit-only, worked and tool-assisted versions."""
    rng = Random(f'calculations:{index}')
    examples = group(index)
    if rng.randrange(3) == 0:
        examples = [_symbolic(rng, x) for x in examples]
    direct, worked, tools = [], [], []
    for sentence, op, a, b in examples:
        answer = str(_OPERATORS[op][0](a, b))
        instruction = rng.choice(_DIGITS)
        direct.append(turns('number', [(f'{sentence} {instruction}', answer)]))
        expression = f'{a} {op} {b} = {answer}'
        # A plain question gets a short solution instead of a fabricated narrative.
        plain = rng.randrange(2)
        question = sentence if plain else f'{sentence} {rng.choice(_WORKED)}'
        worked.append(turns('worked', [(question, expression)]))
        tools.append(_tool_request(rng, sentence, op, a, b, answer))
    return direct, worked, tools
