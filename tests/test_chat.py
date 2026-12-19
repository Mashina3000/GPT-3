from nexus_ru.chat import build_prompt_ids, clean_answer


class CharacterTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))


def test_clean_answer_stops_at_next_role():
    assert clean_answer("Здравствуйте!\n### user:\nПривет") == "Здравствуйте!"


def test_prompt_keeps_current_user_and_system_when_old_turns_are_removed():
    history = [
        ("user", "Старый вопрос"),
        ("assistant", "Старый ответ"),
        ("user", "Ещё один старый вопрос"),
        ("assistant", "Ещё один ответ"),
        ("user", "Новый вопрос"),
    ]
    ids = build_prompt_ids(CharacterTokenizer(), history, "Ты NEXUS", 100, 20)
    prompt = bytes(ids).decode("utf-8")
    assert "Ты NEXUS" in prompt
    assert "Новый вопрос" in prompt
    assert "Старый вопрос" not in prompt
    assert prompt.endswith("### assistant:\n")
    assert len(ids) <= 80


def test_long_user_message_is_truncated_without_losing_role_header():
    history = [("user", "Очень длинное сообщение. " * 100)]
    ids = build_prompt_ids(CharacterTokenizer(), history, "Ты NEXUS", 96, 24)
    prompt = bytes(ids).decode("utf-8")
    assert "### system:" in prompt
    assert "### user:" in prompt
    assert prompt.endswith("### assistant:\n")
    assert len(ids) <= 72
