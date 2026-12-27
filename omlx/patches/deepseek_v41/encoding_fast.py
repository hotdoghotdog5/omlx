# SPDX-License-Identifier: Apache-2.0
"""UP7-P1 parity-complete fast DeepSeek-V4.1 prompt renderer.

Matches ``omlx/patches/deepseek_v41/encoding.py`` (including the live
``tool_calls[*].function.arguments`` ``IMAGE_PLACEHOLDER`` fix) while:
- avoiding ``copy.deepcopy`` across untouched history dicts,
- hoisting ``last_user_idx`` once for strict ``O(M)`` scaling,
- sanitizing ``IMAGE_PLACEHOLDER`` across ``content``, ``reasoning_content``,
  ``content_blocks``, list ``tool_result``, and ``tool_calls[*].function.arguments``,
- preserving ``messages[n_prev - 1]`` metadata (``task``, ``tool_calls``,
  ``wo_eos``) for incremental suffix rendering,
- applying ``processing.py:168-171`` (virtual system prepend when ``tools`` is
  non-empty and ``messages[0]["role"] != "system"``), ``continue_final_message``,
  and ``add_generation_prompt=False`` header stripping,
- exposing dual ``(body_end_char, header_end_char)`` turn boundaries for
  ``TurnTrieNode``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .encoding import (
    ASSISTANT_SP_TOKEN,
    DEFAULT_REASONING_EFFORT,
    DS_TASK_SP_TOKENS,
    IMAGE_PLACEHOLDER,
    IMAGE_SANITIZE_REPLACEMENT,
    LATEST_REMINDER_SP_TOKEN,
    REASONING_EFFORT_MAPPINGS,
    REASONING_EFFORT_TEMPLATE,
    SYSTEM_SP_TOKEN,
    USER_SP_TOKEN,
    VALID_TASKS,
    _extract_image,
    _is_image_block,
    _tool_name_for_encoding,
    assistant_msg_template,
    assistant_msg_wo_eos_template,
    bos_token,
    dsml_token,
    latest_reminder_msg_template,
    render_tools,
    response_format_template,
    system_msg_template,
    thinking_end_token,
    thinking_start_token,
    thinking_template,
    to_json,
    tool_call_tag_name,
    tool_call_template,
    tool_calls_block_name,
    tool_calls_from_openai_format,
    tool_calls_template,
    tool_output_template,
    tool_parameter_tag_name,
    tools_from_openai_format,
    user_msg_template,
)

_KEEP_ROLES = frozenset(
    {"user", "system", "tool", "latest_reminder", "direct_search_results"}
)


@dataclass(slots=True)
class TurnBoundary:
    """Dual character boundary around a rendered message for ``TurnTrieNode``."""

    msg_index: int
    body_end_char: int
    header_end_char: int
    role: str
    task: str | None
    wo_eos: bool
    has_tool_calls: bool


_ESCAPED_IMAGE_PLACEHOLDER_RE = re.compile(
    r"<(?:\\+u[fF][fF]5[cC]|｜)deepseek_image(?:\\+u[fF][fF]5[cC]|｜)>"
)


def _sanitize_str(text: str) -> str:
    if IMAGE_PLACEHOLDER in text or "deepseek_image" in text:
        text = text.replace(IMAGE_PLACEHOLDER, IMAGE_SANITIZE_REPLACEMENT)
        if "deepseek_image" in text:
            text = _ESCAPED_IMAGE_PLACEHOLDER_RE.sub(IMAGE_SANITIZE_REPLACEMENT, text)
    return text


def _sanitize_nested(value: Any) -> Any:
    if isinstance(value, str):
        return _sanitize_str(value)
    if isinstance(value, list):
        return [_sanitize_nested(item) for item in value]
    if isinstance(value, dict):
        return {
            _sanitize_str(k) if isinstance(k, str) else k: _sanitize_nested(v)
            for k, v in value.items()
        }
    return value


def _sanitize_tool_calls_shallow(tool_calls: Any) -> Any:
    if not isinstance(tool_calls, list) or not tool_calls:
        return tool_calls
    out: list[Any] = []
    changed = False
    for tc in tool_calls:
        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
            fn = tc["function"]
            args = fn.get("arguments")
            new_args = _sanitize_nested(args)
            if new_args != args:
                new_fn = dict(fn)
                new_fn["arguments"] = new_args
                new_tc = dict(tc)
                new_tc["function"] = new_fn
                out.append(new_tc)
                changed = True
                continue
        out.append(tc)
    return out if changed else tool_calls


def _process_blocks_fast(
    blocks: list[Any], image_placeholder: str = IMAGE_PLACEHOLDER
) -> tuple[list[Any], list[dict[str, Any]]]:
    new_blocks: list[Any] = []
    images: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            new_blocks.append(block)
            continue
        if _is_image_block(block):
            new_blocks.append({"type": "text", "text": image_placeholder})
            images.append(_extract_image(block))
        elif block.get("type") == "tool_result" and isinstance(
            block.get("content"), list
        ):
            nested_blocks, nested_images = _process_blocks_fast(
                block["content"], image_placeholder
            )
            new_block = dict(block)
            new_block["content"] = nested_blocks
            new_blocks.append(new_block)
            images.extend(nested_images)
        elif block.get("type") == "text":
            text = block.get("text") or ""
            if IMAGE_PLACEHOLDER in text or "deepseek_image" in text:
                new_block = dict(block)
                new_block["text"] = _sanitize_str(text)
                new_blocks.append(new_block)
            else:
                new_blocks.append(block)
        else:
            new_blocks.append(block)
    return new_blocks, images


def _preprocess_image_messages_fast(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    processed: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = dict(raw_msg)
        content = msg.get("content")
        if isinstance(content, str) and (
            IMAGE_PLACEHOLDER in content or "deepseek_image" in content
        ):
            msg["content"] = _sanitize_str(content)
        reasoning_content = msg.get("reasoning_content")
        if isinstance(reasoning_content, str) and (
            IMAGE_PLACEHOLDER in reasoning_content
            or "deepseek_image" in reasoning_content
        ):
            msg["reasoning_content"] = _sanitize_str(reasoning_content)
        if "tool_calls" in msg:
            msg["tool_calls"] = _sanitize_tool_calls_shallow(msg.get("tool_calls"))

        if isinstance(msg.get("content"), list) and "content_blocks" not in msg:
            msg["content_blocks"] = msg.pop("content")

        if msg.get("content_blocks"):
            new_blocks, msg_images = _process_blocks_fast(msg["content_blocks"])
            msg["content_blocks"] = new_blocks
            images.extend(msg_images)
            if not isinstance(msg.get("content"), str):
                texts = [
                    block.get("text", "")
                    for block in new_blocks
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                msg["content"] = "\n\n".join(texts)

        processed.append(msg)
    return processed, images


def _merge_tool_messages_fast(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for raw_msg in messages:
        role = raw_msg.get("role")
        if role == "tool":
            tool_block = {
                "type": "tool_result",
                "tool_use_id": raw_msg.get("tool_call_id", ""),
                "content": raw_msg.get("content", ""),
            }
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
            ):
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append({"role": "user", "content_blocks": [tool_block]})
        elif role == "user":
            blocks = raw_msg.get("content_blocks")
            if blocks is None:
                blocks_list: list[Any] = [
                    {"type": "text", "text": raw_msg.get("content", "")}
                ]
            else:
                blocks_list = list(blocks)
            if (
                merged
                and merged[-1].get("role") == "user"
                and "content_blocks" in merged[-1]
                and merged[-1].get("task") is None
            ):
                merged[-1]["content_blocks"].extend(blocks_list)
            else:
                new_msg = dict(raw_msg)
                new_msg["content_blocks"] = blocks_list
                merged.append(new_msg)
        else:
            merged.append(dict(raw_msg))
    return merged


def _sort_tool_results_fast(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last_tool_call_order: dict[str, int] = {}
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx
        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [
                b for b in msg["content_blocks"] if b.get("type") == "tool_result"
            ]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0),
                )
                s_idx = 0
                new_blocks: list[Any] = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[s_idx])
                        s_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks
    return messages


def _find_last_user_idx_fast(messages: list[dict[str, Any]]) -> int:
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role == "user" or (role == "system" and idx > 0):
            return idx
    return -1


def _drop_thinking_fast(
    messages: list[dict[str, Any]], last_user_idx: int
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role in _KEEP_ROLES or idx >= last_user_idx:
            result.append(msg)
        elif role == "assistant":
            copied = dict(msg)
            copied.pop("reasoning_content", None)
            result.append(copied)
    return result


def _render_reasoning_effort_fast(
    index: int, thinking_mode: str, effort: str | int | None
) -> str:
    eff = DEFAULT_REASONING_EFFORT if effort is None else effort
    valid = (type(eff) is int and 1 <= eff <= 100) or eff in REASONING_EFFORT_MAPPINGS
    if not valid:
        raise ValueError(
            "Invalid reasoning effort for deepseek_v41: "
            f"{eff}, should be int within [1,100] or {list(REASONING_EFFORT_MAPPINGS)}"
        )
    if type(eff) is str:
        eff = REASONING_EFFORT_MAPPINGS[eff]
    if index == 0 and thinking_mode == "thinking":
        return REASONING_EFFORT_TEMPLATE.format(budget=eff)
    return ""


def _encode_args_to_dsml_fast(tool_call: dict[str, Any]) -> str:
    arguments = tool_call["arguments"]
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": tool_call["arguments"]}
    arguments = _sanitize_nested(arguments)
    parts: list[str] = []
    for k, v in arguments.items():
        is_str = "true" if isinstance(v, str) else "false"
        val_s = v if isinstance(v, str) else to_json(v)
        parts.append(
            f'<{dsml_token}{tool_parameter_tag_name} name="{k}" string="{is_str}">'
            f"{val_s}</{dsml_token}{tool_parameter_tag_name}>"
        )
    return "\n".join(parts)


def render_message_fast(
    index: int,
    messages: list[dict[str, Any]],
    thinking_mode: str,
    *,
    last_user_idx: int,
    drop_thinking: bool = True,
    reasoning_effort: str | int | None = None,
) -> tuple[str, str]:
    """Render ``messages[index]`` returning ``(body_str, transition_header_str)``."""
    if not (0 <= index < len(messages)):
        raise IndexError(f"message index {index} out of range for len={len(messages)}")
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f"Invalid thinking_mode `{thinking_mode}`")

    msg = messages[index]
    role = msg.get("role")
    content = msg.get("content")
    tools = msg.get("tools")
    response_format = msg.get("response_format")
    tool_calls = msg.get("tool_calls")
    reasoning_content = msg.get("reasoning_content")
    wo_eos = msg.get("wo_eos", False)

    if tools:
        tools = tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)

    eff_prompt = _render_reasoning_effort_fast(index, thinking_mode, reasoning_effort)
    body = (
        SYSTEM_SP_TOKEN
        if index == 0 and (eff_prompt or role == "system")
        else ""
    )
    body += eff_prompt

    if role == "system":
        if index > 0:
            body += SYSTEM_SP_TOKEN
        body += system_msg_template.format(content=content or "")
        if tools:
            body += "\n\n" + render_tools(tools)
        if response_format:
            body += "\n\n" + response_format_template.format(
                schema=to_json(response_format)
            )
    elif role == "user":
        body += USER_SP_TOKEN
        content_blocks = msg.get("content_blocks")
        if content_blocks:
            parts: list[str] = []
            for block in content_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    parts.append(block.get("text", ""))
                elif block_type == "tool_result":
                    tool_content = block.get("content", "")
                    if isinstance(tool_content, list):
                        text_parts: list[str] = []
                        for b in tool_content:
                            if b.get("type") == "text":
                                text_parts.append(b.get("text", ""))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
                        tool_content = "\n\n".join(text_parts)
                    parts.append(tool_output_template.format(content=tool_content))
                else:
                    parts.append(f"[Unsupported {block_type}]")
            body += "\n\n".join(parts)
        else:
            body += user_msg_template.format(content=content or "")
    elif role == "latest_reminder":
        body += LATEST_REMINDER_SP_TOKEN + latest_reminder_msg_template.format(
            content=content
        )
    elif role == "tool":
        raise NotImplementedError(
            "deepseek_v41 merges tool messages into user; preprocess with merge_tool_messages()"
        )
    elif role == "assistant":
        thinking_part = ""
        tc_content = ""
        if tool_calls:
            tc_list = [
                tool_call_template.format(
                    dsml_token=dsml_token,
                    tool_call_tag_name=tool_call_tag_name,
                    name=_tool_name_for_encoding(tc),
                    arguments=_encode_args_to_dsml_fast(tc),
                )
                for tc in tool_calls
            ]
            tc_content = "\n\n" + tool_calls_template.format(
                dsml_token=dsml_token,
                tool_calls="\n".join(tc_list),
                tc_block_name=tool_calls_block_name,
            )
        summary_content = content or ""
        rc = reasoning_content or ""
        prev_has_task = index - 1 >= 0 and messages[index - 1].get("task") is not None
        if (
            thinking_mode == "thinking"
            and not prev_has_task
            and (not drop_thinking or index > last_user_idx)
        ):
            thinking_part = (
                thinking_template.format(reasoning_content=rc) + thinking_end_token
            )
        tmpl = assistant_msg_wo_eos_template if wo_eos else assistant_msg_template
        body += tmpl.format(
            reasoning=thinking_part,
            content=summary_content,
            tool_calls=tc_content,
        )
    else:
        raise NotImplementedError(f"Unknown role: {role}")

    if index + 1 < len(messages) and messages[index + 1].get("role") not in (
        "assistant",
        "latest_reminder",
    ):
        return body, ""

    header = ""
    task = msg.get("task")
    if task is not None:
        if task not in VALID_TASKS:
            raise ValueError(
                f"Invalid task: '{task}'. Valid tasks are: {list(VALID_TASKS)}"
            )
        task_sp_token = DS_TASK_SP_TOKENS[task]
        if task != "action":
            header = task_sp_token
        else:
            header = (
                ASSISTANT_SP_TOKEN
                + (
                    thinking_end_token
                    if thinking_mode != "thinking"
                    else thinking_start_token
                )
                + task_sp_token
            )
    elif role == "user" or (role == "system" and index > 0):
        header = ASSISTANT_SP_TOKEN
        if (not drop_thinking and thinking_mode == "thinking") or (
            drop_thinking and thinking_mode == "thinking" and index >= last_user_idx
        ):
            header += thinking_start_token
        else:
            header += thinking_end_token

    return body, header


def prepare_messages_with_tools(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    continue_final_message: bool = False,
) -> list[dict[str, Any]]:
    """Apply ``processing.py:168-171`` rules without mutating caller objects."""
    prepared = [dict(m) for m in messages]
    if tools:
        if not prepared or prepared[0].get("role") != "system":
            prepared.insert(0, {"role": "system", "content": ""})
        prepared[0]["tools"] = tools
    if (
        continue_final_message
        and prepared
        and prepared[-1].get("role") == "assistant"
    ):
        prepared[-1]["wo_eos"] = True
    return prepared


def encode_messages_fast(
    messages: list[dict[str, Any]],
    thinking_mode: str,
    context: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: str | int | None = None,
    return_multi_modal_data: bool = False,
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
    index_offset: int = 0,
    prev_tail_msg: dict[str, Any] | None = None,
) -> Any:
    """Fast O(M) V4.1 encoder with 100% parity against fixed ``encoding.py``."""
    base_messages = (
        prepare_messages_with_tools(
            messages, tools=tools, continue_final_message=continue_final_message
        )
        if (tools or continue_final_message)
        else messages
    )
    ctx_in = context or []
    processed_ctx, _ = _preprocess_image_messages_fast(ctx_in) if ctx_in else ([], [])
    processed_msgs, images = _preprocess_image_messages_fast(base_messages)

    merged_msgs = _merge_tool_messages_fast(processed_msgs)
    merged_ctx = _merge_tool_messages_fast(processed_ctx) if processed_ctx else []
    combined_for_sort = merged_ctx + merged_msgs
    sorted_all = _sort_tool_results_fast(combined_for_sort)
    if merged_ctx:
        merged_ctx = sorted_all[: len(merged_ctx)]
    merged_msgs = sorted_all[len(merged_ctx) :]

    full_messages = merged_ctx + merged_msgs
    prefix = bos_token if add_default_bos_token and len(merged_ctx) == 0 else ""

    effective_drop = drop_thinking and not any(m.get("tools") for m in full_messages)
    last_user_idx = _find_last_user_idx_fast(full_messages)

    if thinking_mode == "thinking" and effective_drop:
        full_messages = _drop_thinking_fast(full_messages, last_user_idx)
        ctx_last_user = _find_last_user_idx_fast(merged_ctx)
        kept_ctx = _drop_thinking_fast(merged_ctx, ctx_last_user)
        num_to_render = len(full_messages) - len(kept_ctx)
        context_len = len(full_messages) - num_to_render
        last_user_idx = _find_last_user_idx_fast(full_messages)
    else:
        num_to_render = len(merged_msgs)
        context_len = len(merged_ctx)

    chunks: list[str] = [prefix] if prefix else []
    if index_offset > 0 and prev_tail_msg is not None:
        # Preserve messages[n_prev-1] metadata (task, tool_calls, wo_eos) during suffix render.
        render_seq = [prev_tail_msg] + full_messages[context_len:]
        eff_last = _find_last_user_idx_fast(render_seq)
        for i in range(1, len(render_seq)):
            body, header = render_message_fast(
                i,
                render_seq,
                thinking_mode,
                last_user_idx=eff_last,
                drop_thinking=effective_drop,
                reasoning_effort=reasoning_effort,
            )
            chunks.append(body)
            chunks.append(header)
    else:
        for i in range(num_to_render):
            body, header = render_message_fast(
                i + context_len,
                full_messages,
                thinking_mode,
                last_user_idx=last_user_idx,
                drop_thinking=effective_drop,
                reasoning_effort=reasoning_effort,
            )
            chunks.append(body)
            chunks.append(header)

    prompt = "".join(chunks)
    if not add_generation_prompt:
        gen_header = ASSISTANT_SP_TOKEN + (
            thinking_start_token if thinking_mode == "thinking" else thinking_end_token
        )
        if prompt.endswith(gen_header):
            prompt = prompt[: -len(gen_header)]

    if return_multi_modal_data:
        return prompt, {"images": images}
    return prompt


def render_with_turn_boundaries(
    messages: list[dict[str, Any]],
    thinking_mode: str,
    *,
    tools: list[dict[str, Any]] | None = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
    reasoning_effort: str | int | None = None,
    prev_tail_msg: dict[str, Any] | None = None,
) -> tuple[str, list[TurnBoundary]]:
    """Render full prompt (or incremental suffix with ``prev_tail_msg``) and return dual boundaries."""
    base_messages = prepare_messages_with_tools(
        messages, tools=tools, continue_final_message=continue_final_message
    )
    processed_msgs, _ = _preprocess_image_messages_fast(base_messages)
    merged_msgs = _sort_tool_results_fast(_merge_tool_messages_fast(processed_msgs))

    if prev_tail_msg is not None:
        render_seq = [prev_tail_msg] + merged_msgs
        start_idx = 1
        effective_drop = drop_thinking and not any(m.get("tools") for m in render_seq)
        last_user_idx = _find_last_user_idx_fast(render_seq)
        chunks = []
        cursor = 0
        boundaries: list[TurnBoundary] = []
        for idx in range(start_idx, len(render_seq)):
            msg = render_seq[idx]
            body, header = render_message_fast(
                idx,
                render_seq,
                thinking_mode,
                last_user_idx=last_user_idx,
                drop_thinking=effective_drop,
                reasoning_effort=reasoning_effort,
            )
            chunks.append(body)
            cursor += len(body)
            body_end = cursor
            chunks.append(header)
            cursor += len(header)
            header_end = cursor
            boundaries.append(
                TurnBoundary(
                    msg_index=idx - 1,
                    body_end_char=body_end,
                    header_end_char=header_end,
                    role=str(msg.get("role") or ""),
                    task=msg.get("task"),
                    wo_eos=bool(msg.get("wo_eos", False)),
                    has_tool_calls=bool(msg.get("tool_calls")),
                )
            )
        prompt = "".join(chunks)
        if not add_generation_prompt:
            gen_header = ASSISTANT_SP_TOKEN + (
                thinking_start_token if thinking_mode == "thinking" else thinking_end_token
            )
            if prompt.endswith(gen_header):
                prompt = prompt[: -len(gen_header)]
                if boundaries and boundaries[-1].header_end_char > len(prompt):
                    last = boundaries[-1]
                    boundaries[-1] = TurnBoundary(
                        msg_index=last.msg_index,
                        body_end_char=min(last.body_end_char, len(prompt)),
                        header_end_char=len(prompt),
                        role=last.role,
                        task=last.task,
                        wo_eos=last.wo_eos,
                        has_tool_calls=last.has_tool_calls,
                    )
        return prompt, boundaries

    effective_drop = drop_thinking and not any(m.get("tools") for m in merged_msgs)
    last_user_idx = _find_last_user_idx_fast(merged_msgs)
    if thinking_mode == "thinking" and effective_drop:
        merged_msgs = _drop_thinking_fast(merged_msgs, last_user_idx)
        last_user_idx = _find_last_user_idx_fast(merged_msgs)

    chunks = [bos_token] if add_default_bos_token else []
    cursor = len(bos_token) if add_default_bos_token else 0
    boundaries = []

    for idx, msg in enumerate(merged_msgs):
        body, header = render_message_fast(
            idx,
            merged_msgs,
            thinking_mode,
            last_user_idx=last_user_idx,
            drop_thinking=effective_drop,
            reasoning_effort=reasoning_effort,
        )
        chunks.append(body)
        cursor += len(body)
        body_end = cursor
        chunks.append(header)
        cursor += len(header)
        header_end = cursor
        boundaries.append(
            TurnBoundary(
                msg_index=idx,
                body_end_char=body_end,
                header_end_char=header_end,
                role=str(msg.get("role") or ""),
                task=msg.get("task"),
                wo_eos=bool(msg.get("wo_eos", False)),
                has_tool_calls=bool(msg.get("tool_calls")),
            )
        )

    prompt = "".join(chunks)
    if not add_generation_prompt:
        gen_header = ASSISTANT_SP_TOKEN + (
            thinking_start_token if thinking_mode == "thinking" else thinking_end_token
        )
        if prompt.endswith(gen_header):
            prompt = prompt[: -len(gen_header)]
            if boundaries and boundaries[-1].header_end_char > len(prompt):
                last = boundaries[-1]
                boundaries[-1] = TurnBoundary(
                    msg_index=last.msg_index,
                    body_end_char=min(last.body_end_char, len(prompt)),
                    header_end_char=len(prompt),
                    role=last.role,
                    task=last.task,
                    wo_eos=last.wo_eos,
                    has_tool_calls=last.has_tool_calls,
                )

    return prompt, boundaries


__all__ = [
    "TurnBoundary",
    "encode_messages_fast",
    "prepare_messages_with_tools",
    "render_message_fast",
    "render_with_turn_boundaries",
]
