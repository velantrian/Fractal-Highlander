from experience.models import ExperienceIngestRequest
from experience.writer import compute_context_hash


def test_experience_stack_redacts_secret_keys_before_hash_or_persistence():
    request = ExperienceIngestRequest(
        task_type="diagnostic",
        stack={
            "python": "3.12",
            "OPENAI_API_KEY": "sk-stack-secret",
            "nested": {
                "password": "nested-password",
                "safe": "visible",
            },
        },
    )

    assert request.stack == {
        "python": "3.12",
        "OPENAI_API_KEY": "[REDACTED]",
        "nested": {
            "password": "[REDACTED]",
            "safe": "visible",
        },
    }

    digest = compute_context_hash(request)
    assert digest
    assert "sk-stack-secret" not in repr(request.stack)
    assert "nested-password" not in repr(request.stack)


def test_experience_stack_redacts_embedded_bearer_and_assignment_forms():
    request = ExperienceIngestRequest(
        stack={
            "header": 'Authorization: Bearer "stack-bearer"',
            "env": "TOKEN='stack-token'",
            "note": "safe text",
        }
    )

    rendered = repr(request.stack)
    assert "stack-bearer" not in rendered
    assert "stack-token" not in rendered
    assert "safe text" in rendered
    assert "[REDACTED]" in rendered


def test_quoted_header_inside_a_shell_argument_keeps_its_quotes():
    # The enclosing shell quote sat behind the token's own closing quote,
    # so the value was replaced together with both of them.
    from experience.redaction import redact_text

    for text, clean in (
        ("curl -H 'Authorization: Bearer \"s3cr3t-value\"' https://x",
         "curl -H 'Authorization: Bearer \"[REDACTED]\"' https://x"),
        ('curl -H "Authorization: Bearer \'s3cr3t-value\'" https://x',
         'curl -H "Authorization: Bearer \'[REDACTED]\'" https://x'),
        ('Authorization: Bearer "s3cr3t"value" x',
         "Authorization: Bearer [REDACTED] x"),
    ):
        once = redact_text(text)
        assert once == clean
        assert redact_text(once) == clean
