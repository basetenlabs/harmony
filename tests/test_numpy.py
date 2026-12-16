"""Check the packed completion path against the public list API."""

from concurrent.futures import ThreadPoolExecutor

import openai_harmony as harmony
import pytest
from openai_harmony import (
    Author,
    Conversation,
    DeveloperContent,
    HarmonyEncodingName,
    Message,
    RenderConversationConfig,
    Role,
    SystemContent,
    ToolDescription,
    load_harmony_encoding,
)

np = pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def encoding():
    return load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)


@pytest.mark.parametrize("drop", [True, False])
@pytest.mark.parametrize("stdlib", [True, False])
def test_packed_completion(encoding, drop, stdlib, monkeypatch):
    if stdlib:
        monkeypatch.setattr(harmony, "_meteorjson", None)
    dev = DeveloperContent.new().with_function_tools(
        [
            ToolDescription.new(
                "lookup",
                "Find a city",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            )
        ]
    )
    conversation = Conversation.from_messages(
        [
            Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
            Message.from_role_and_content(Role.DEVELOPER, dev),
            Message.from_role_and_content(Role.USER, "Hello 🌎").adding_content("東京"),
            Message.from_role_and_content(Role.ASSISTANT, "plan").with_channel(
                "analysis"
            ),
            Message.from_role_and_content(Role.ASSISTANT, '{"city":"東京"}')
            .with_recipient("functions.lookup")
            .with_channel("commentary")
            .with_content_type("json"),
            Message.from_author_and_content(
                Author.new(Role.TOOL, "functions.lookup"), "result"
            )
            .with_recipient("assistant")
            .with_channel("commentary"),
            Message.from_role_and_content(Role.ASSISTANT, "answer").with_channel(
                "final"
            ),
        ]
    )
    config = RenderConversationConfig(auto_drop_analysis=drop)
    suffix = [200005, 35644, 200008]
    expected = encoding.render_conversation_for_completion(
        conversation, Role.ASSISTANT, config
    )
    result = encoding.render_conversation_for_completion_numpy(
        conversation, Role.ASSISTANT, config, suffix_tokens=suffix
    )
    assert result.dtype == np.uint32
    assert result.ndim == 1 and result.flags.c_contiguous
    assert not result.flags.owndata
    assert result.tolist() == expected + suffix


def test_concurrent_buffers_are_independent(encoding):
    conversation = Conversation.from_messages(
        [Message.from_role_and_content(Role.USER, "hello") for _ in range(100)]
    )
    expected = encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)

    def render(_):
        return encoding.render_conversation_for_completion_numpy(
            conversation, Role.ASSISTANT
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(render, range(12)))
    assert all(tokens.tolist() == expected for tokens in results)
    results[0][0] = 0
    assert results[1].tolist() == expected


def test_invalid_suffix(encoding):
    with pytest.raises(OverflowError):
        encoding.render_conversation_for_completion_numpy(
            Conversation(), Role.ASSISTANT, suffix_tokens=[-1]
        )


def test_reject_nonfinite_schema(encoding):
    tool = ToolDescription.new(
        "lookup", "Find a city", parameters={"minimum": float("inf")}
    )
    dev = DeveloperContent.new().with_function_tools([tool])
    conversation = Conversation.from_messages(
        [Message.from_role_and_content(Role.DEVELOPER, dev)]
    )
    for render in (
        encoding.render_conversation_for_completion,
        encoding.render_conversation_for_completion_numpy,
    ):
        with pytest.raises(ValueError):
            render(conversation, Role.ASSISTANT)
