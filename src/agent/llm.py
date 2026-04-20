from typing import Any, Dict, List, Optional

import requests
from langchain_core.language_models.llms import LLM
from langchain_deepseek import ChatDeepSeek

from src.env_utils import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    TEXT2SQL_BASE_URL,
    TEXT2SQL_ENDPOINT,
)


def get_llm(temperature: float = 0) -> ChatDeepSeek:
    return ChatDeepSeek(
        temperature=temperature,
        model_name="deepseek-chat",
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
    )


class Text2SQLLLM(LLM):
    base_url: str
    endpoint: str = "/text2sql"
    timeout: int = 60

    @property
    def _llm_type(self) -> str:
        return "text2sql_http"

    def _build_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.endpoint.lstrip('/')}"

    def _extract_text(self, data: Dict[str, Any]) -> str:
        if data.get("status") == "error":
            raise ValueError(
                f"Text2SQL 接口返回错误: {data.get('message', 'unknown error')}"
            )
        for key in ("sql", "text", "answer", "output"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        raise ValueError(f"Text2SQL 接口未返回可用 SQL 文本: {data}")

    def _post_text2sql(self, payload: Dict[str, str]) -> Dict[str, Any]:
        response = requests.post(self._build_url(), json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(f"Text2SQL 接口响应格式错误: {data}")
        return data

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> str:
        del stop, run_manager, kwargs
        payloads = [
            {"question": prompt, "demo": "", "evidence": ""},
            {"question": prompt, "demo": "[]", "evidence": "[]"},
        ]
        last_error: Optional[Exception] = None
        for payload in payloads:
            try:
                data = self._post_text2sql(payload)
                return self._extract_text(data)
            except ValueError as exc:
                last_error = exc
                continue
        raise ValueError(f"Text2SQL 调用失败: {last_error}")


def get_text2sql_llm(
    base_url: Optional[str] = None,
    endpoint: Optional[str] = None,
    timeout: int = 60,
) -> Text2SQLLLM:
    resolved_base_url = base_url or TEXT2SQL_BASE_URL
    resolved_endpoint = endpoint or TEXT2SQL_ENDPOINT or "/text2sql"
    if not resolved_base_url:
        raise ValueError("TEXT2SQL_BASE_URL 未配置，请在 .env 中设置。")
    return Text2SQLLLM(
        base_url=resolved_base_url,
        endpoint=resolved_endpoint,
        timeout=timeout,
    )
