"""Tests for the EnvelopeProfile primitive + envelope serialization."""

from __future__ import annotations

import json

import pytest

from envelcost.config import CodingTask, load_tasks
from envelcost.envelope import (
    ENVELOPE_NAMES,
    EnvelopeProfile,
    ToolDef,
    all_envelopes,
    get_envelope,
    measure_envelope,
)
from envelcost.tokenizer import Tokenizer


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer()


@pytest.fixture(scope="module")
def tasks():
    return load_tasks()


def test_three_envelopes_registered():
    envs = all_envelopes()
    assert set(envs) == set(ENVELOPE_NAMES)
    native = get_envelope("deepseek-native")
    assert native.is_baseline is True
    assert get_envelope("openai-shape").is_baseline is False
    assert get_envelope("claude-code-cliproxy").is_baseline is False


def test_get_envelope_unknown_raises():
    with pytest.raises(ValueError, match="unknown envelope"):
        get_envelope("nope")


def test_tooldef_serialization():
    t = ToolDef("edit", "edit a file", {"type": "object", "properties": {}})
    native = t.native_block()
    openai = t.openai_block()
    assert "[tool:edit]" in native
    block = json.loads(openai)
    assert block["type"] == "function"
    assert block["function"]["name"] == "edit"
    # OpenAI block is materially more verbose than the native inline block.
    assert len(openai) > len(native)


def test_envelope_serialize_grows_with_turns(tasks, tokenizer):
    task = tasks.tasks[0]
    native = get_envelope("deepseek-native")
    openai = get_envelope("openai-shape")
    native_text = native.serialize(task)
    openai_text = openai.serialize(task)
    # The openai-shape envelope must be larger: it repeats the verbose JSON
    # tools array and wraps every turn in a heavy tool_calls message.
    assert len(openai_text) > len(native_text)
    # Serialize is deterministic across calls (reproducible benchmark).
    assert native.serialize(task) == native_text


def test_envelope_sha_is_stable(tasks):
    task = tasks.tasks[0]
    native = get_envelope("deepseek-native")
    sha = native.envelope_sha(task)
    assert len(sha) == 16
    assert native.envelope_sha(task) == sha  # stable hash


def test_measure_native_is_baseline(tasks, tokenizer):
    task = tasks.tasks[0]
    native = get_envelope("deepseek-native")
    prof = measure_envelope(task, native, tokenizer)
    assert prof.harness == "deepseek-native"
    assert prof.multiplier_vs_baseline == 1.0
    assert prof.envelope_overhead_tokens == 0
    assert prof.tool_call_envelope_sha
    assert prof.tokenizer_name == "deepseek"
    assert prof.tokenizer_source == tokenizer.source("deepseek")


def test_measure_openai_exceeds_native(tasks, tokenizer):
    task = tasks.tasks[0]
    native = get_envelope("deepseek-native")
    openai = get_envelope("openai-shape")
    native_prof = measure_envelope(task, native, tokenizer)
    # Shared-tokenizer basis: count the native baseline with the same cl100k
    # tokenizer used for openai-shape so the multiplier isolates format cost.
    shared_native = tokenizer.count(native.billed_input_text(task), "openai")
    openai_prof = measure_envelope(
        task, openai, tokenizer, baseline_input_tokens=shared_native
    )
    assert openai_prof.input_tokens >= native_prof.input_tokens
    assert openai_prof.envelope_overhead_tokens > 0
    # The cross-harness multiplier is the load-bearing m1 number: openai-shape
    # on DeepSeek must burn materially more tokens than native.
    assert openai_prof.multiplier_vs_baseline > 1.5
    assert openai_prof.multiplier_vs_baseline == round(
        openai_prof.input_tokens / shared_native, 4
    )
    assert openai_prof.tokenizer_name == "openai"
    assert openai_prof.tokenizer_source == tokenizer.source("openai")


def test_envelope_profile_to_dict_roundtrip(tasks, tokenizer):
    task = tasks.tasks[0]
    env = get_envelope("openai-shape")
    prof = measure_envelope(
        task, env, tokenizer, baseline_input_tokens=100, quality_score=1.0
    )
    d = prof.to_dict()
    assert d["harness"] == "openai-shape"
    assert d["measured_at"] == prof.measured_at.isoformat()
    assert d["multiplier_vs_baseline"] == prof.multiplier_vs_baseline
    assert d["tokenizer_name"] == "openai"
    assert d["tokenizer_source"] in ("real", "fallback")


def test_tokenizer_source_reports_real_or_fallback(tokenizer):
    for name in ("openai", "deepseek"):
        assert tokenizer.source(name) in ("real", "fallback")
    # source() agrees with availability once the tokenizer was consulted.
    tokenizer.count("hello", "openai")
    assert tokenizer.source("openai") == (
        "real" if tokenizer.openai_available else "fallback"
    )


def test_envelope_names_order():
    # deepseek-native is the baseline (first) by contract.
    assert ENVELOPE_NAMES[0] == "deepseek-native"


# fix-openai-envelope-utf8-serialization: the openai-shape envelope must
# serialize non-ASCII tool text as UTF-8 wire JSON, not \uXXXX escapes.

CHINESE_TOOL = ToolDef(
    name="read",
    description="读取目标文件的内容",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string", "description": "目标文件的路径"}},
        "required": ["path"],
    },
)

ASCII_TOOL = ToolDef(
    name="read",
    description="read a file",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string", "description": "absolute file path"}},
        "required": ["path"],
    },
)


def test_openai_block_serializes_non_ascii_as_utf8(tokenizer):
    block = CHINESE_TOOL.openai_block()
    assert "\\u" not in block
    assert "读取目标文件的内容" in block
    assert block == json.dumps(
        json.loads(block), separators=(",", ":"), ensure_ascii=False
    )
    # Wire-UTF-8 token count, not the inflated escaped form (~93 tokens).
    assert tokenizer.count(block, "openai") == 49
    native = CHINESE_TOOL.native_block()
    assert tokenizer.count(native, "openai") == 17


def test_openai_block_ascii_unchanged(tokenizer):
    block = ASCII_TOOL.openai_block()
    assert block == json.dumps(
        json.loads(block), separators=(",", ":"), ensure_ascii=False
    )
    # ensure_ascii=False leaves ASCII-only output untouched.
    assert tokenizer.count(block, "openai") == 43


def test_openai_turn_wrapper_serializes_non_ascii_call_args_as_utf8(tokenizer):
    task = CodingTask(
        task_id="任务-001",
        prompt="修复这个文件",
        tools=[CHINESE_TOOL],
        tool_call_sequence=[CHINESE_TOOL],
        turns=1,
    )
    text = get_envelope("openai-shape").serialize(task)
    assert "\\u" not in text
    utf8_args = json.dumps(
        {"query": "任务-001", "turn": 1}, separators=(",", ":"), ensure_ascii=False
    )
    assert utf8_args in text
    # The escaped JSON form would carry \uXXXX and a larger token count.
    escaped_args = json.dumps(
        {"query": "任务-001", "turn": 1}, separators=(",", ":")
    )
    assert tokenizer.count(utf8_args, "openai") < tokenizer.count(escaped_args, "openai")

