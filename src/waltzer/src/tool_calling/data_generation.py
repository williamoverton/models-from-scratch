"""Build deterministic interactions from bundled, inert tool simulations."""

from collections.abc import Callable
from contextlib import closing
import hashlib
from importlib import import_module
import inspect
import json
from pathlib import Path
from pkgutil import iter_modules
import random
import string

from shared.corpus import QA_SOURCE, held_out_document, qa_pairs

from . import schemas
from .schema_types import Assistant, Call, Decision, InvalidCombination, Parameter, Schema, Task, Tool, User

DEFAULT_SEED = 42
SPLITS = ("train", "validation")
SPLIT_BUDGETS = {"train": (175, 6), "validation": (100, 2)}
SCHEMA_COUNTS = {"train": 1198, "validation": 12}
_MAX_TOOLS = 5
_MAX_TASKS = 10

STACK_EXCHANGE_SOURCE = "stack-exchange"
_QA_SCHEMA_IDS = {
    True: f"{STACK_EXCHANGE_SOURCE}/with-tools",
    False: f"{STACK_EXCHANGE_SOURCE}/no-tools",
}



def _strings(values, label):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{label} must be a nonempty list or tuple of strings")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{label} must contain nonempty strings")


class _TraceFormatter(string.Formatter):
    """Resolve dotted fields from structured offline results."""

    def get_field(self, field_name, args, kwargs):
        root, *parts = field_name.split(".")
        value = kwargs[root]
        for part in parts:
            value = value[part]
        return value, root


_FORMATTER = _TraceFormatter()


def _template(template, fields, label):
    try:
        for _, name, spec, _ in string.Formatter().parse(template):
            if name is not None and name.split(".", 1)[0] not in fields:
                raise ValueError(f"unknown field {name!r}")
            if spec and ("{" in spec or "}" in spec):
                raise ValueError("nested format fields are not supported")
        return _FORMATTER.vformat(template, (), fields)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError(f"invalid {label}: {exc}") from exc


def _add_prompt_newline(template, rng):
    """Occasionally insert a newline in literal prompt text, never in a field."""
    if rng.random() >= 0.2:
        return template
    try:
        parts = list(string.Formatter().parse(template))
    except ValueError:
        return template  # Let _template report malformed templates consistently.
    separators = []
    brace_depth = 0
    quoted = False
    single_quoted = False
    for part_index, (literal, _, _, _) in enumerate(parts):
        for index, char in enumerate(literal):
            if char == '"' and not single_quoted:
                quoted = not quoted
            elif char == "'" and not quoted:
                if single_quoted and (index + 1 == len(literal) or not literal[index + 1].isalnum()):
                    single_quoted = False
                elif not single_quoted and (index == 0 or not literal[index - 1].isalnum()):
                    single_quoted = True
            elif not quoted and not single_quoted and char == "{":
                brace_depth += 1
            elif not quoted and not single_quoted and char == "}" and brace_depth:
                brace_depth -= 1
            elif (char == " " and not quoted and not single_quoted and not brace_depth
                  and 0 < index < len(literal) - 1
                  and literal[index - 1].isalpha() and literal[index + 1].isalpha()):
                separators.append((part_index, index))
    if not separators:
        return template
    part_index, index = rng.choice(separators)
    rebuilt = []
    for current, (literal, name, spec, conversion) in enumerate(parts):
        if current == part_index:
            literal = literal[:index + 1] + "\n" + literal[index + 1:]
        rebuilt.append(literal.replace("{", "{{").replace("}", "}}"))
        if name is not None:
            field = "{" + name
            if conversion is not None:
                field += "!" + conversion
            if spec:
                field += ":" + spec
            rebuilt.append(field + "}")
    return "".join(rebuilt)


def _validate_schema(schema, simulations, source):
    """Reject malformed definitions before emitting examples."""
    if not isinstance(schema, Schema):
        raise ValueError(f"{source}: SCHEMA must be a Schema")
    if not isinstance(schema.id, str) or not schema.id:
        raise ValueError(f"{source}: schema id must be a nonempty string")
    if not isinstance(schema.tools, (list, tuple)) or len(schema.tools) < _MAX_TOOLS:
        raise ValueError(f"{source}: must define at least {_MAX_TOOLS} tools")
    if schema.offer_all_tools and len(schema.tools) != _MAX_TOOLS:
        raise ValueError(f"{source}: a fixed catalog must define exactly {_MAX_TOOLS} tools")
    tools = {}
    tool_names = set()
    for tool in schema.tools:
        if not isinstance(tool, Tool) or not isinstance(tool.id, str) or not tool.id or tool.id in tools:
            raise ValueError(f"{source}: tools must have unique nonempty IDs")
        _strings(tool.names, f"{source}: tool {tool.id} names")
        _strings(tool.descriptions, f"{source}: tool {tool.id} descriptions")
        if tool_names.intersection(tool.names):
            raise ValueError(f"{source}: tool {tool.id} display names overlap another tool")
        tool_names.update(tool.names)
        if not isinstance(tool.parameters, (list, tuple)):
            raise ValueError(f"{source}: tool {tool.id} parameters must be a list or tuple")
        aliases = set()
        for parameter in tool.parameters:
            if not isinstance(parameter, Parameter):
                raise ValueError(f"{source}: each parameter must be a Parameter")
            _strings(parameter.names, f"{source}: parameter names")
            if len(set(parameter.names)) != len(parameter.names) or aliases.intersection(parameter.names):
                raise ValueError(f"{source}: parameter names must be unique within tool {tool.id}")
            aliases.update(parameter.names)
        tools[tool.id] = tool
    if not isinstance(schema.tasks, (list, tuple)) or not 1 <= len(schema.tasks) <= _MAX_TASKS:
        raise ValueError(f"{source}: must define 1–{_MAX_TASKS} tasks")
    if not isinstance(simulations, dict):
        raise ValueError(f"{source}: SIMULATIONS must map tool IDs to (prepare, resolve) pairs")
    task_tools = set()
    task_ids = set()
    for task in schema.tasks:
        if not isinstance(task, Task) or not isinstance(task.id, str) or not task.id:
            raise ValueError(f"{source}: each task must have a nonempty id")
        if task.id in task_ids:
            raise ValueError(f"{source}: duplicate task id {task.id!r}")
        task_ids.add(task.id)
        if not isinstance(task.traces, (list, tuple)) or not task.traces:
            raise ValueError(f"{source}: task {task.id} needs trace alternatives")
        for trace in task.traces:
            task_tools.update(_validate_trace(trace, task.id, tools, simulations, source))
        if not callable(task.cases):
            raise ValueError(f"{source}: task {task.id} cases must be callable")
        try:
            inspect.signature(task.cases).bind(random.Random(0), 1)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{source}: task {task.id} cases must accept rng and count: {exc}") from exc
        for name in ("case_count", "presentations_per_case"):
            value = getattr(task, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{source}: task {task.id} {name} must be a positive integer or None")
    if simulations.keys() != task_tools:
        raise ValueError(f"{source}: SIMULATIONS keys must match the task tool IDs")


def _validate_trace(trace, task_id, tools, simulations, source):
    """Validate authored steps and the offline signatures they call."""
    label = f"{source}: task {task_id}"
    if (not isinstance(trace, (list, tuple)) or not trace
            or not isinstance(trace[0], User) or not isinstance(trace[-1], Assistant)):
        raise ValueError(f"{label}: trace must start with User and end with Assistant")
    required = set()
    result_names = set()
    for step in trace:
        if isinstance(step, (User, Assistant)):
            _strings(step.variants, f"{label} message variants")
            continue
        if not isinstance(step, Call) or step.tool_id not in tools:
            raise ValueError(f"{label}: expected a call to a schema tool")
        if not step.save_as.isidentifier() or step.save_as in result_names:
            raise ValueError(f"{label}: call result names must be unique identifiers")
        result_names.add(step.save_as)
        required.add(step.tool_id)
        simulation = simulations.get(step.tool_id)
        if not isinstance(simulation, tuple) or len(simulation) != 2 or not all(map(callable, simulation)):
            raise ValueError(f"{label}: expected (prepare, resolve) for tool {step.tool_id}")
        prepare, resolve = simulation
        names = [parameter.names[0] for parameter in tools[step.tool_id].parameters]
        if step.arguments is not None and step.arguments.keys() != set(names):
            raise ValueError(f"{label}: call arguments must match {step.tool_id}'s semantic parameters")
        try:
            inspect.signature(prepare).bind(task_id=task_id, case={})
            inspect.signature(resolve).bind(**dict.fromkeys(names, "example"))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{label}: incompatible simulation for {step.tool_id}: {exc}") from exc
    if not 1 <= len(required) <= _MAX_TOOLS:
        raise ValueError(f"{label}: trace must use between 1 and {_MAX_TOOLS} distinct tools")
    return required


def _load_schemas(split):
    """Import only the model's bundled modules, preserving source schema order."""
    package = import_module(f"{schemas.__name__}.{split}")
    modules = sorted(
        item.name for item in iter_modules(package.__path__)
        if not item.ispkg and not item.name.startswith("_")
    )
    if len(modules) != SCHEMA_COUNTS[split]:
        raise ValueError(
            f"Expected {SCHEMA_COUNTS[split]} bundled {split} schemas, found {len(modules)}."
        )
    loaded = []
    ids = set()
    for name in modules:
        module = import_module(f"{package.__name__}.{name}")
        filename = f"{name}.py"
        source = f"{split}/{filename}"
        schema = getattr(module, "SCHEMA", None)
        simulations = getattr(module, "SIMULATIONS", None)
        _validate_schema(schema, simulations, source)
        if schema.id in ids:
            raise ValueError(f"{source}: duplicate schema id {schema.id!r} in {split}")
        ids.add(schema.id)
        loaded.append((filename, schema, simulations))
    return sorted(loaded, key=lambda item: item[1].id)


def _rng(seed, split, schema_id, task_id, stream):
    key = json.dumps([seed, split, schema_id, task_id, stream], ensure_ascii=False, separators=(",", ":"))
    return random.Random(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big"))


def _render_tool(tool: Tool, rng: random.Random) -> tuple[dict, list[str]]:
    """Render any offered tool without knowing whether the task calls it."""
    parameters = list(tool.parameters)
    rng.shuffle(parameters)
    return {
        "name": rng.choice(tool.names),
        "description": rng.choice(tool.descriptions),
        "parameters": [rng.choice(parameter.names) for parameter in parameters],
    }, [parameter.names[0] for parameter in parameters]


def _sample_tools(catalog, required, rng, display_rng):
    """Include every called tool, add alternatives, and shuffle the catalog."""
    count = round(rng.gauss(3, 1))
    while not 1 <= count <= _MAX_TOOLS:
        count = round(rng.gauss(3, 1))
    count = max(count, len(required))
    alternatives = [tool for tool in catalog if tool.id not in required]
    offered = [tool for tool in catalog if tool.id in required]
    offered.extend(rng.sample(alternatives, count - len(offered)))
    rng.shuffle(offered)
    rendered = {tool.id: _render_tool(tool, display_rng) for tool in offered}
    return [definition for definition, _ in rendered.values()], rendered


def _prepare_call(step, task_id, case, simulations):
    """Get the case fields and semantic arguments for an implicit call."""
    prepare, _ = simulations[step.tool_id]
    decision = prepare(task_id=task_id, case=case)
    if not isinstance(decision, Decision) or not isinstance(decision.fields, dict) or not isinstance(decision.arguments, dict):
        raise ValueError("prepare must return a Decision with dict fields and arguments")
    return decision


def _resolve_trace(trace, task, case, tools, simulations, source):
    """Resolve each call once per case and snapshot only the fields visible at each turn."""
    first = next(step for step in trace if isinstance(step, Call))
    initial = _prepare_call(first, task.id, case, simulations) if first.arguments is None else None
    fields = dict(case if initial is None else initial.fields)
    resolved = []
    for step in trace:
        if not isinstance(step, Call):
            resolved.append((step, fields.copy()))
            continue
        if step.arguments is None:
            decision = initial if step is first else _prepare_call(step, task.id, case, simulations)
            arguments = decision.arguments
            fields.update(decision.fields)
        else:
            arguments = {key: _template(value, fields, f"{source}: call argument")
                         for key, value in step.arguments.items()}
        expected = {parameter.names[0] for parameter in tools[step.tool_id].parameters}
        if arguments.keys() != expected or any(not isinstance(value, str) for value in arguments.values()):
            raise ValueError(f"{source}: {step.tool_id} needs string arguments matching its semantic parameters")
        if step.save_as in fields:
            raise ValueError(f"{source}: result name {step.save_as!r} conflicts with a case field")
        _, resolve = simulations[step.tool_id]
        result = resolve(**arguments)
        if not isinstance(result, (str, dict)):
            raise ValueError(f"{source}: {step.tool_id} must return text or a structured dict")
        fields[step.save_as] = result
        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, sort_keys=True)
        resolved.append((step, (arguments, content)))
    return resolved


def _render_messages(resolved, shown, rng, whitespace_rng, source):
    """Emit calls and tool results separately, using the shown aliases and parameter order."""
    messages = []
    orders = []
    argument_values = [value for step, payload in resolved if isinstance(step, Call) for value in payload[0].values()]
    for step, payload in resolved:
        if isinstance(step, Call):
            arguments, content = payload
            definition, order = shown[step.tool_id]
            orders.append(order)
            messages.append({"role": "assistant", "tool_call": {
                "name": definition["name"], "arguments": [arguments[name] for name in order],
            }})
            messages.append({"role": "tool", "content": content})
        else:
            template = rng.choice(step.variants)
            text = _template(template, payload, f"{source}: message")
            if isinstance(step, User) and whitespace_rng is not None:
                augmented = _add_prompt_newline(template, whitespace_rng)
                if augmented != template:
                    candidate = _template(augmented, payload, f"{source}: user message")
                    if all(value not in text or value in candidate for value in argument_values):
                        text = candidate
            messages.append({"role": "user" if isinstance(step, User) else "assistant", "content": text})
    return messages, orders


def _generate_schema(split, filename, schema, simulations, output, seed):
    """Write bounded presentations from simulated inputs and results."""
    tools = {tool.id: tool for tool in schema.tools}
    source = f"{split}/{filename}"
    for task in sorted(schema.tasks, key=lambda item: item.id):
        # A fixed catalog cannot expose which branch of a conditional trace will run.
        required = [
            tools.keys() if schema.offer_all_tools else {step.tool_id for step in trace if isinstance(step, Call)}
            for trace in task.traces
        ]
        default_cases, default_presentations = SPLIT_BUDGETS[split]
        case_count = task.case_count if task.case_count is not None else default_cases
        presentations_per_case = (task.presentations_per_case
                                  if task.presentations_per_case is not None else default_presentations)
        case_rng = _rng(seed, split, schema.id, task.id, "cases")
        presentation_rng = _rng(seed, split, schema.id, task.id, "presentations")
        whitespace_rng = _rng(seed, split, schema.id, task.id, "whitespace") if split == "train" else None
        tools_rng = _rng(seed, split, schema.id, task.id, "tools")
        display_rng = _rng(seed, split, schema.id, task.id, "tool-display")
        trace_rng = _rng(seed, split, schema.id, task.id, "trace")
        cases = iter(task.cases(case_rng, case_count))
        for _ in range(case_count):
            try:
                case = next(cases)
            except StopIteration as exc:
                raise ValueError(f"{source}: task {task.id} yielded fewer than {case_count} cases") from exc
            if not isinstance(case, dict):
                raise ValueError(f"{source}: task {task.id} case must be a dict")
            resolved_traces = {}
            for _ in range(presentations_per_case):
                index = trace_rng.randrange(len(task.traces)) if len(task.traces) > 1 else 0
                if index not in resolved_traces:
                    try:
                        resolved_traces[index] = _resolve_trace(task.traces[index], task, case, tools, simulations, source)
                    except InvalidCombination:
                        resolved_traces[index] = None
                resolved = resolved_traces[index]
                if resolved is None:
                    continue
                offered, shown = _sample_tools(schema.tools, required[index], tools_rng, display_rng)
                messages, orders = _render_messages(resolved, shown, presentation_rng, whitespace_rng, source)
                execution = {"schema_file": source, "schema_id": schema.id, "task_id": task.id,
                             "semantic_parameter_order": orders[0]}
                if len(orders) > 1:
                    execution["semantic_parameter_orders"] = orders
                record = {"tools": offered, "messages": messages, "execution": execution}
                output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        try:
            next(cases)
        except StopIteration:
            pass
        else:
            raise ValueError(f"{source}: task {task.id} yielded more than {case_count} cases")

def write_structured_splits(directory: Path, *, seed: int = DEFAULT_SEED) -> None:
    """Generate each seeded split into a new directory, without any live tools."""
    directory.mkdir(exist_ok=False)
    for split in SPLITS:
        with (directory / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as output:
            for filename, schema, simulations in _load_schemas(split):
                _generate_schema(split, filename, schema, simulations, output, seed)


def write_qa_examples(files: list[Path], emit: Callable[[str, dict], bool], *, seed: int) -> dict[str, int]:
    """Offer every raw QA pair, keeping repeated questions in the same split."""
    catalogs = {split: [schema.tools for _, schema, _ in _load_schemas(split)] for split in SPLITS}
    tools_rng = {split: _rng(seed, split, STACK_EXCHANGE_SOURCE, "", "tools") for split in SPLITS}
    display_rng = {split: _rng(seed, split, STACK_EXCHANGE_SOURCE, "", "tool-display") for split in SPLITS}
    counts = {split: {True: 0, False: 0} for split in SPLITS}
    overlength = dict.fromkeys(SPLITS, 0)
    prefix = QA_SOURCE.encode("ascii") + b"\0"
    with closing(qa_pairs(files)) as pairs:
        for document_id, question, answer in pairs:
            split = "validation" if held_out_document(prefix, document_id) else "train"
            accepted = counts[split]
            record = {
                "tools": [],
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                "execution": {},
            }
            # Prefer the underrepresented type. If the tools make a row too
            # long, the complete pair may still fit without them.
            with_tools = accepted[True] <= accepted[False]
            if with_tools:
                rng = tools_rng[split]
                catalog = rng.choice(catalogs[split])
                record["tools"], _ = _sample_tools(catalog, (), rng, display_rng[split])
                record["execution"]["schema_id"] = _QA_SCHEMA_IDS[True]
                if not emit(split, record):
                    with_tools = False
            if not with_tools:
                record["tools"] = []
                record["execution"]["schema_id"] = _QA_SCHEMA_IDS[False]
                if not emit(split, record):
                    overlength[split] += 1
                    continue
            accepted[with_tools] += 1
    for split in SPLITS:
        for offered, schema_id in _QA_SCHEMA_IDS.items():
            if not counts[split][offered]:
                raise ValueError(f"No {split} records for {schema_id} fit the context length.")
    return overlength
