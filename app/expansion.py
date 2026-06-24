from __future__ import annotations

import json
import re
import urllib.request

from app.config import Settings


def expand_question(question: str, settings: Settings) -> list[str]:
    if not settings.query_expansion_enabled:
        return []
    if not settings.openai_api_key:
        raise RuntimeError("Query expansion is enabled but no OpenAI-compatible API key is configured.")
    endpoint = settings.openai_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": settings.llm_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Sinh tối đa 8 từ khóa pháp lý tiếng Việt giúp truy hồi văn bản. "
                    "Chỉ trả về các từ khóa, cách nhau bằng dấu phẩy."
                ),
            },
            {"role": "user", "content": question},
        ],
        "temperature": 0.1,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.openai_api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=settings.request_timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body["choices"][0]["message"].get("content") or ""
    terms = [item.strip(" -*\t\n\r") for item in re.split(r"[,;\n]", content)]
    return list(dict.fromkeys(item for item in terms if item))[:8]

