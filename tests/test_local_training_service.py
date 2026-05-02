from app.services.local_training_service import format_messages_for_training


class _TokenizerWithoutTemplate:
    pass


def test_format_messages_for_training_falls_back_to_plain_text():
    text = format_messages_for_training(
        [
            {"role": "developer", "content": "Follow instructions."},
            {"role": "user", "content": "Classify the transaction."},
            {"role": "assistant", "content": "{\"status\": \"matched\"}"},
        ],
        _TokenizerWithoutTemplate(),
    )

    assert "DEVELOPER: Follow instructions." in text
    assert "USER: Classify the transaction." in text
