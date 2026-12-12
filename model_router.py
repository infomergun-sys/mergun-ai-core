import os
import json
import urllib.request
import urllib.error
from typing import Dict, Any, Optional


class ModelRouter:
    """
    Merguniin model duudlagiig neg dor tovloruulekh interface.
    """

    def __init__(self) -> None:
        self.provider = os.getenv("MODEL_PROVIDER", "openai").strip().lower()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        self.ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()

    def generate(
        self,
        prompt: str,
        system_prompt: str = "Ta Mergun boloj mongol kheleer todorkhoi, nyagt, naidvartai khariulna.",
        task_type: str = "chat",
        model_override: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 1200,
    ) -> Dict[str, Any]:
        if self.provider == "ollama":
            return self._call_ollama(
                prompt=prompt,
                system_prompt=system_prompt,
                model=model_override or self.ollama_model,
                temperature=temperature,
            )
        return self._call_openai(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model_override or self.openai_model,
            temperature=temperature,
            max_tokens=max_tokens,
            require_complete=task_type in ("code_trial", "code_plan"),
            structured=task_type == "code_plan",
        )

    def _call_openai(
        self,
        prompt: str,
        system_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        require_complete: bool = False,
        structured: bool = False,
    ) -> Dict[str, Any]:
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY tokhiruulaagui baina.")

        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if structured:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json; charset=utf-8",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
                data = json.loads(raw)
                if require_complete and data["choices"][0].get("finish_reason") != "stop":
                    raise RuntimeError("Incomplete generation")
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                return {
                    "ok": True,
                    "provider": "openai",
                    "model": model,
                    "text": text,
                    "usage": usage,
                }
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI HTTP {e.code}: {err_body}") from e

    def _call_ollama(
        self,
        prompt: str,
        system_prompt: str,
        model: str,
        temperature: float,
    ) -> Dict[str, Any]:
        url = f"{self.ollama_url}/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read().decode("utf-8")
                data = json.loads(raw)
                text = data.get("message", {}).get("content", "")
                return {
                    "ok": True,
                    "provider": "ollama",
                    "model": model,
                    "text": text,
                    "usage": {
                        "prompt_eval_count": data.get("prompt_eval_count", 0),
                        "eval_count": data.get("eval_count", 0),
                    },
                }
        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama kholboltyn aldaa ({self.ollama_url}): {e}") from e