import asyncio
import base64
import io
import math
from pathlib import Path
from typing import Any

import httpx


def _mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "application/octet-stream"


def image_data_url(path: str, max_side: int | None = None) -> str:
    image_path = Path(path)
    if max_side is None:
        raw = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:{_mime_type(image_path)};base64,{raw}"
    # opt-in resize: fewer vision tokens -> less KV cache per request, higher
    # concurrency headroom on the server. Other call sites are unaffected.
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    raw = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{raw}"


async def image_data_url_async(path: str, max_side: int | None = None) -> str:
    return await asyncio.to_thread(image_data_url, path, max_side)


class VLLMClient:
    def __init__(
        self,
        api_base_url: str,
        model: str,
        timeout: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 512,
        enable_thinking: bool = False,
        send_thinking_kwarg: bool = True,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        # Qwen-specific; Gemma and other families reject this chat-template kwarg
        self.send_thinking_kwarg = send_thinking_kwarg
        self._client: httpx.AsyncClient | None = None
        self._client_lock = asyncio.Lock()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            async with self._client_lock:
                if self._client is None:
                    self._client = httpx.AsyncClient(
                        timeout=self.timeout,
                        limits=httpx.Limits(
                            max_connections=512,
                            max_keepalive_connections=128,
                        ),
                    )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def chat(
        self,
        prompt: str,
        image_path: str | None = None,
        image_paths: list[str] | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        image_max_side: int | None = None,
    ) -> dict[str, Any]:
        if self.api_base_url.startswith("fake://"):
            return self._fake_response(prompt, logprobs=logprobs)

        if self.enable_thinking and prompt.startswith("/no_think"):
            # the /no_think directive would suppress reasoning regardless of the kwarg
            prompt = prompt.split("\n", 1)[1] if "\n" in prompt else ""

        paths = list(image_paths) if image_paths else ([image_path] if image_path else [])
        content: str | list[dict[str, Any]] = prompt
        if paths:
            content = [{"type": "text", "text": prompt}]
            for path in paths:
                content.append({"type": "image_url",
                                "image_url": {"url": await image_data_url_async(path, image_max_side)}})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.send_thinking_kwarg:
            payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        if logprobs:
            payload["logprobs"] = True
            if top_logprobs is not None:
                payload["top_logprobs"] = top_logprobs

        client = await self._get_client()
        response = await client.post(f"{self.api_base_url}/chat/completions", json=payload)
        response.raise_for_status()
        return response.json()

    def _fake_response(self, prompt: str, logprobs: bool = False) -> dict[str, Any]:
        if logprobs:
            content = "A"
            top = [
                {"token": "A", "logprob": math.log(0.7)},
                {"token": "B", "logprob": math.log(0.1)},
                {"token": "C", "logprob": math.log(0.1)},
                {"token": "D", "logprob": math.log(0.1)},
            ]
            return {
                "choices": [
                    {
                        "message": {"content": content},
                        "logprobs": {"content": [{"token": content, "top_logprobs": top}]},
                    }
                ]
            }
        if "Cue item:" in prompt:
            text = (
                '{"question":"Which visible street feature is described by the cue?",'
                '"choices":{"A":"A sidewalk is visible.","B":"The image is indoors.",'
                '"C":"No street is visible.","D":"The scene is underwater."},'
                '"answer":"A","rationale":"The cue describes a visible street feature."}'
            )
        else:
            text = (
                '{"cues":[{"aspect_id":"sidewalks","aspect":"Sidewalks",'
                '"cue":"A sidewalk is visible along the street edge.","grounded":true}]}'
            )
        return {"choices": [{"message": {"content": text}}]}
