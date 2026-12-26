"""Tool-use framing shared by preparation and generation; controls are inert."""

from collections.abc import Iterator, Sequence
from enum import StrEnum

from model_tokenizer import Tokenizer


class _Control(StrEnum):
    TOOL = "<TOOL>"
    PARAMS = "<PARAMS>"
    DELIMETER = "<DELIMETER>"  # Preserve the source protocol spelling.
    DESCRIPTION = "<DESCRIPTION>"
    TOOL_END = "<TOOL_END>"
    USER = "<USER>"
    TOOL_CALL = "<TOOL_CALL>"
    EXECUTE = "<EXECUTE>"
    TOOL_RESULT = "<TOOL_RESULT>"
    TOOL_RESULT_END = "<TOOL_RESULT_END>"
    ASSISTANT = "<ASSISTANT>"
    END_OF_DOCUMENT = "<END_OF_DOCUMENT>"


CONTROL_TOKENS = tuple(marker.value for marker in _Control)


def _parts(record: dict) -> Iterator[tuple[str, bool]]:
    """Yield text or a control, annotated with whether the model predicts it."""
    for tool in record["tools"]:
        yield _Control.TOOL, False
        yield tool["name"], False
        yield _Control.PARAMS, False
        if not isinstance(tool["parameters"], list):
            raise ValueError("Tool parameters must be a list.")
        for index, parameter in enumerate(tool["parameters"]):
            if index:
                yield _Control.DELIMETER, False
            yield parameter, False
        yield _Control.DESCRIPTION, False
        yield tool["description"], False
        yield _Control.TOOL_END, False

    for message in record["messages"]:
        role = message["role"]
        if role == "user":
            yield _Control.USER, False
            yield message["content"], False
        elif role == "tool":
            yield _Control.TOOL_RESULT, False
            yield message["content"], False
            yield _Control.TOOL_RESULT_END, False
        elif role == "assistant":
            content = message.get("content")
            call = message.get("tool_call")
            if content is None and call is None:
                raise ValueError("Assistant message needs content or a tool call.")
            yield _Control.ASSISTANT, False
            if content is not None:
                yield content, True
            if call is not None:
                yield _Control.TOOL_CALL, True
                yield call["name"], True
                if not isinstance(call["arguments"], list):
                    raise ValueError("Tool call arguments must be a list.")
                for argument in call["arguments"]:
                    yield _Control.DELIMETER, True
                    yield argument, True
                yield _Control.EXECUTE, True
        else:
            raise ValueError(f"Unsupported message role: {role!r}")


def _ordinary_text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected a text field to be a string.")
    return value


def _encode_piece(tokenizer: Tokenizer, value: str) -> Sequence[int]:
    if isinstance(value, _Control):
        return (tokenizer.control_token_ids[value.value],)
    return tokenizer.encode(_ordinary_text(value))


def spaced_case(case: dict) -> dict:
    """Open user text and each argument with a space. Keep names and earlier replies verbatim."""
    messages = []
    for msg in case["messages"]:
        if msg["role"] == "user":
            msg = {**msg, "content": " " + _ordinary_text(msg["content"])}
        elif "tool_call" in msg:
            call = msg["tool_call"]
            arguments = [" " + _ordinary_text(value) for value in call["arguments"]]
            msg = {**msg, "tool_call": {**call, "arguments": arguments}}
        messages.append(msg)
    return {**case, "messages": messages}


def format_prefix(tokenizer: Tokenizer, record: dict) -> list[int]:
    """Frame supplied history and open a new assistant turn for generation."""
    messages = record["messages"]
    if not messages or messages[-1]["role"] not in ("user", "tool"):
        raise ValueError("Generation history must end with a user or tool message.")
    tokens = []
    for value, _ in _parts(record):
        tokens.extend(_encode_piece(tokenizer, value))
    tokens.append(tokenizer.control_token_ids[_Control.ASSISTANT.value])
    return tokens


def format_prompt(tokenizer: Tokenizer, user_text: str, tools: list[dict]) -> list[int]:
    """Frame the tool definitions and user turn as a generation prefix."""
    return format_prefix(tokenizer, {"tools": tools, "messages": [{"role": "user", "content": user_text}]})


def format_record(tokenizer: Tokenizer, record: dict) -> dict:
    """Return one complete sequence with True only for assistant-predicted IDs."""
    tokens = []
    loss_mask = []
    for value, generated in _parts(record):
        ids = _encode_piece(tokenizer, value)
        tokens.extend(ids)
        loss_mask.extend([generated] * len(ids))
    tokens.append(tokenizer.control_token_ids[_Control.END_OF_DOCUMENT.value])
    loss_mask.append(True)
    return {"tokens": tokens, "loss_mask": loss_mask}
