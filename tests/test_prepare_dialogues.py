from scripts.prepare_dialogues import validate_messages


def test_validate_messages_keeps_valid_user_assistant_turns():
    messages = [
        {"role": "user", "content": "Привет"},
        {"role": "assistant", "content": "Здравствуйте"},
    ]
    assert validate_messages({"messages": messages}) == messages


def test_validate_messages_rejects_invalid_turn_order():
    messages = [
        {"role": "user", "content": "Первый"},
        {"role": "user", "content": "Второй"},
        {"role": "assistant", "content": "Ответ"},
    ]
    assert validate_messages({"messages": messages}) is None
