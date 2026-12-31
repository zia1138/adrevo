"""Text-only Inkling 2 adapter for the Fireworks Cookbook's TITO sidecar."""

import hashlib
import json
import re
from pathlib import Path

from fireworks.training.sdk import TITOError, TITOParsedAssistant
from training.renderer.tito._errors import renderer_parse_error
from training.renderer.tito.plugins import TITORendererExtension, register_tito_extension
from training.renderer.tito.shared import (
    TITORendererCertification,
    _ensure_tool_call_ids,
    _normalize_template_messages,
    _plain,
    validate_no_dynamic_template_fields,
)

RENDERER = "inkling2_text"
TOKENIZER = "thinkingmachines/Inkling-2-Small"
REVISION = "2ad1157016e1aac77b6ff1b770e7c05229403134"
_FINGERPRINT = "268ae558cb5b9389af1291990ec2608a02f2ea7979289bd6320c27e33476293a"
_STOP = "<|content_model_end_sampling|>"
_KINDS = ("text", "thinking", "tool_error", "invoke_tool_text", "invoke_tool_json")


def _escape_markers(value):
    if isinstance(value, str):
        return value.replace("<|", "<|~")
    if isinstance(value, dict):
        return {_escape_markers(key): _escape_markers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_escape_markers(item) for item in value]
    return value


class InklingTITORenderer:
    renderer_id = RENDERER

    def __init__(self, tokenizer, certification):
        self.tokenizer = tokenizer
        self.certification_id = certification.certification_id
        self.tokenizer_fingerprint = certification.tokenizer_fingerprint
        token_id = tokenizer.convert_tokens_to_ids
        self.model = token_id("<|message_model|>")
        self.end = token_id("<|end_message|>")
        self.stop = token_id(_STOP)
        self.kinds = {token_id(f"<|content_{kind}|>"): kind for kind in _KINDS}
        self.controls = {
            token_id(f"<|{marker}|>")
            for marker in (
                "message_user", "message_system", "message_tool", "content_image",
                "content_xml", "begin_of_text", "endoftext",
            )
        } | self.kinds.keys() | {self.model, self.end, self.stop}
        markers = sorted(
            (token.content for token in tokenizer.added_tokens_decoder.values() if token.special),
            key=len,
            reverse=True,
        )
        self.specials = re.compile("(" + "|".join(map(re.escape, markers)) + ")")

    def stop_sequences(self, request):
        return (_STOP,)

    def render_contract_id(self, request):
        contract = [self.certification_id, request.model, _plain(request.tools)]
        return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()

    def render_conversation_tokens(self, request):
        validate_no_dynamic_template_fields(request)
        wire = request.wire_value()
        messages = _normalize_template_messages(wire["messages"] if wire is not None else request.messages)
        tools = _plain(wire.get("tools") if wire is not None else request.tools)
        for message in messages:
            content = message.get("content")
            if isinstance(content, list) and any(
                not isinstance(part, str)
                and (not isinstance(part, dict) or part.get("type") not in {"text", "input_text"})
                for part in content
            ):
                raise TITOError("tito_invalid_request", 400, "Inkling TITO accepts text only")
            if "reasoning_content" not in message and "reasoning" in message:
                message["reasoning_content"] = message["reasoning"]
        rendered = self.tokenizer.apply_chat_template(
            _escape_markers(messages),
            tools=_escape_markers(tools),
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort=0.9,
        )
        # Only the template's framing becomes special tokens.
        tokens = []
        for index, part in enumerate(self.specials.split(rendered)):
            if index % 2:
                tokens.append(self.tokenizer.convert_tokens_to_ids(part))
            elif part:
                tokens.extend(
                    self.tokenizer.encode(
                        part.replace("<|~", "<|"), add_special_tokens=False, split_special_tokens=True
                    )
                )
        return tokens

    def _blocks(self, completion_ids, finish_reason):
        """Read typed assistant blocks using token IDs as delimiters."""
        cursor = 0
        while cursor < len(completion_ids):
            start = completion_ids[cursor]
            if start == self.stop and cursor == len(completion_ids) - 1:
                return
            if start != self.model:
                break
            cursor += 1
            name_start = cursor
            while cursor < len(completion_ids) and completion_ids[cursor] not in self.controls:
                cursor += 1
            if cursor == len(completion_ids) or completion_ids[cursor] not in self.kinds:
                break
            name = self.tokenizer.decode(completion_ids[name_start:cursor])
            kind = self.kinds[completion_ids[cursor]]
            cursor += 1
            body_start = cursor
            while cursor < len(completion_ids) and completion_ids[cursor] not in self.controls:
                cursor += 1
            if cursor == len(completion_ids) or completion_ids[cursor] != self.end:
                break
            yield kind, name, self.tokenizer.decode(completion_ids[body_start:cursor])
            cursor += 1
        else:
            # The sampler can omit the final stop token from the returned IDs.
            return
        if finish_reason != "length":
            raise renderer_parse_error("Invalid Inkling assistant block", reason_code="unclean_parse")

    def parse_assistant(self, request, completion_ids, completion_text, finish_reason):
        text, reasoning, calls = [], [], []
        for kind, name, body in self._blocks(completion_ids, finish_reason):
            if kind == "thinking":
                reasoning.append(body)
            elif kind == "invoke_tool_json":
                try:
                    call = json.loads(body)
                    function, arguments = call["name"], call["args"]
                    if not isinstance(function, str) or not function or not isinstance(arguments, dict):
                        raise ValueError("Invalid tool name or arguments")
                    if name and name != function:
                        raise ValueError("Tool name differs from block header")
                except (KeyError, TypeError, ValueError):
                    raise renderer_parse_error(
                        "Invalid Inkling JSON tool call", reason_code="tool_invalid_argument"
                    ) from None
                calls.append({"type": "function", "function": {"name": function, "arguments": arguments}})
            else:
                text.append(body)

        message = {"role": "assistant", "content": "".join(text)}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if calls:
            message["tool_calls"] = calls
            message = _ensure_tool_call_ids(message, [len(request.messages), *completion_ids])
        output_kind = "tool_calls" if calls else "reasoning" if reasoning else "text"
        return TITOParsedAssistant(message=message, output_kind=output_kind)


def register():
    """Register on the trainer host and when the sidecar unpacks this module."""
    register_tito_extension(TITORendererExtension(
        name=RENDERER,
        certifications=(TITORendererCertification(
            certification_id=f"inkling2-text@{REVISION[:8]}-full-history-v1",
            renderer_names=frozenset({RENDERER}),
            tokenizer_fingerprint=_FINGERPRINT,
            renderer_factory=InklingTITORenderer,
        ),),
        sidecar_source_root=Path(__file__).resolve().parent,
        sidecar_entry_point="inkling_tito:register",
    ))
