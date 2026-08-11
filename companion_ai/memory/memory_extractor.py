"""Extract facts/preferences from conversations to store as long-term memories."""

import httpx


EXTRACTION_PROMPT = """You are a memory extraction system. Given the following conversation exchange, extract any important facts, preferences, or personal details that should be remembered long-term.

Output ONLY a JSON array of strings, each being one distinct fact/preference. If nothing noteworthy, output an empty array [].

User said: {user_text}
Assistant replied: {assistant_text}

Extract memorable facts (JSON array):"""


class MemoryExtractor:
    def __init__(self, model: str = "qwen3.5:4b",
                 ollama_url: str = "http://localhost:11434"):
        self.model = model
        self.ollama_url = ollama_url

    def extract(self, user_text: str, assistant_text: str) -> list[str]:
        prompt = EXTRACTION_PROMPT.format(
            user_text=user_text, assistant_text=assistant_text
        )
        resp = httpx.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 256},
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "").strip()

        try:
            import json
            start = raw.find("[")
            end = raw.rfind("]") + 1
            if start >= 0 and end > start:
                facts = json.loads(raw[start:end])
                if isinstance(facts, list):
                    return [f for f in facts if isinstance(f, str) and f.strip()]
        except (json.JSONDecodeError, ValueError):
            pass
        return []
