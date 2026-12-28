"""Read Nemotron and SmolTalk traces as individual, inert Waltzer decisions."""

import ast
import json
from collections.abc import Iterator


def _unique(pairs):
    """Reject ambiguous keys instead of silently choosing the last argument."""
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError('Invalid or duplicate key')
        result[key] = value
    return result


def _literal(node):
    """Read only dictionaries and scalar literals from a Python-style tool payload."""
    if isinstance(node, ast.Dict):
        return _unique((_literal(k), _literal(v)) for k, v in zip(node.keys, node.values))
    if isinstance(node, ast.Constant):
        return node.value
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)):
        value = node.operand.value
        return -value if isinstance(node.op, ast.USub) else value
    raise ValueError('Not a literal tool payload')


def _object(value):
    """Decode JSON or the single-quoted dictionaries used inside SmolTalk tags."""
    if isinstance(value, str):
        try:
            value = json.loads(value, object_pairs_hook=_unique)
        except json.JSONDecodeError:
            value = _literal(ast.parse(value.strip(), mode='eval').body)
    if not isinstance(value, dict):
        raise TypeError('Expected an object')
    return value


def _text(value):
    """Require nonblank text without rewriting its whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Expected nonempty text')
    return value


def _menu(source, record, options):
    """Choose fixed signatures from declarations alone, before reading any calls."""
    declarations = record.get('tools') or []
    if options.get('python_tools'):
        raise ValueError('Unsupported Python tool definitions')
    if options.get('xml_tools'):
        if source != 'smol_tools' or declarations:
            raise ValueError('Unexpected tool definitions')
        declarations = [line for block in options['xml_tools']
                        for line in _text(block).splitlines() if line.strip()]

    signatures = {}
    tools = []
    for declaration in declarations:
        spec = _object(declaration)
        if spec.get('type') != 'function':
            raise ValueError('Unsupported tool type')
        function = _object(spec['function'])
        name = _text(function['name'])
        schema = _object(function['parameters'])
        properties = _object(schema.get('properties', {}))
        required = schema.get('required', [])
        if (name in signatures or schema.get('type', 'object') != 'object'
                or not isinstance(required, list) or not properties.keys() >= set(required)):
            raise ValueError('Invalid tool declaration')

        # Waltzer cannot omit positional slots. Only expose the required subset;
        # a call supplying an optional argument cannot use this signature.
        parameters = [_text(key) for key in properties if key in required]
        signatures[name] = parameters
        if source == 'smol_tools' and name == 'final_answer':
            if parameters != ['answer']:
                raise ValueError('Unknown final answer format')
            continue
        description = function.get('description') or ''
        if not isinstance(description, str):
            raise TypeError('Invalid tool description')
        tools.append({'name': name, 'parameters': parameters, 'description': description})
    return tools, signatures


def _argument(value):
    """Preserve strings and spell scalar numbers and booleans as JSON."""
    if isinstance(value, str):
        return value
    if type(value) not in (int, float, bool):
        raise ValueError('Unsupported argument')
    return json.dumps(value, allow_nan=False)


def _assistant(source, message, signatures):
    """Separate the private thought, visible action and optional result correlation ID."""
    thought = message.get('reasoning_content') or ''
    content = message.get('content')
    calls = message.get('tool_calls') or []
    call_id = None
    if source in ('smol_if', 'smol_tools'):
        content = _text(content).strip()
        if content.startswith('<think>'):
            thought, close, content = content.removeprefix('<think>').partition('</think>')
            if not close:
                raise ValueError('Unfinished thought')
            content = content.strip()
    if not isinstance(thought, str) or any(tag in thought or tag in (content or '')
                                          for tag in ('<think>', '</think>')):
        raise ValueError('Ambiguous thought')

    if calls:
        if source != 'tools' or content or not isinstance(calls, list) or len(calls) != 1:
            raise ValueError('Expected a single call without prose')
        call = _object(calls[0])
        if call.get('type') != 'function':
            raise ValueError('Unsupported call type')
        function = _object(call['function'])
        call_id = call.get('id')
    elif content and ('<tool_call>' in content or '</tool_call>' in content):
        if (source != 'smol_tools' or not content.startswith('<tool_call>')
                or not content.endswith('</tool_call>')):
            raise ValueError('Unsupported inline call')
        function = _object(content.removeprefix('<tool_call>').removesuffix('</tool_call>'))
    else:
        return thought.strip(), {'role': 'assistant', 'content': _text(content)}, None

    name = _text(function['name'])
    parameters = signatures[name]
    arguments = _object(function['arguments'])
    if arguments.keys() != set(parameters):
        raise ValueError('Arguments do not match the fixed signature')
    values = [_argument(arguments[key]) for key in parameters]
    if source == 'smol_tools' and name == 'final_answer':
        return thought.strip(), {'role': 'assistant', 'content': _text(values[0])}, None
    proposal = {'name': name, 'arguments': values}
    return thought.strip(), {'role': 'assistant', 'tool_call': proposal}, call_id


def iter_cases(source: str, record: dict) -> Iterator[dict]:
    """Yield complete supervised decisions up to the first unrepresentable transition."""
    if source not in ('tools', 'chat', 'instructions', 'smol_tools', 'smol_if'):
        return
    try:
        options = _object(record.get('chat_template_kwargs') or {})
        tools, signatures = _menu(source, record, options)
        messages = record['messages']
        mask = _object(record.get('metadata') or {}).get('train_turns_mask')
        if mask is not None and (not isinstance(mask, list) or len(mask) != len(messages)):
            return

        context = []
        if custom := options.get('custom_instructions'):
            context.append(_text(custom))
        history = []
        expected = 'user'
        call_id = None
        for index, raw in enumerate(messages):
            message = _object(raw)
            role = message['role']
            if role == 'system' and not history:
                if message.get('content'):
                    context.append(_text(message['content']))
                continue
            if role != expected:
                return
            if role == 'assistant':
                thought, target, call_id = _assistant(source, message, signatures)
                if thought and (mask is None or mask[index] is True):
                    yield {'tools': tools, 'messages': history.copy(),
                           'target': target, 'thought': thought}
                history.append(target)
                expected = 'tool' if 'tool_call' in target else 'user'
            else:
                if role == 'tool' and message.get('tool_call_id') != call_id:
                    return
                content = _text(message['content'])
                if context:
                    content = '\n\n'.join([*context, content])
                    context.clear()
                history.append({'role': role, 'content': content})
                expected = 'assistant'
    except (KeyError, TypeError, ValueError, SyntaxError, RecursionError, OverflowError):
        # Never resume after dropping part of the visible history.
        return
