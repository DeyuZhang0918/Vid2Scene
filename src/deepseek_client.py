import base64
import io
import json
import os
import time

import numpy as np
import requests
from PIL import Image
from dotenv import load_dotenv


class DeepSeekClient:
    backend = "deepseek"

    def __init__(self, model="deepseek-flash", timeout=300, max_retries=3):
        load_dotenv()
        self.api_key = os.environ.get("DEEPSEEK_API_KEY")
        self.base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.before_request = None
        self.after_request = None
        if not self.api_key or self.api_key == "sk-your-key-here":
            raise RuntimeError("DEEPSEEK_API_KEY is missing or still a placeholder in .env")
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        })

    @staticmethod
    def _image_content(image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype(np.uint8), mode="RGB")
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=90)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded}", "detail": "original"},
        }

    def complete_json(self, system_prompt, user_prompt, images=None, max_tokens=4096, *, task=None):
        content = [{
            "type": "text",
            "text": user_prompt + "\nReturn only one valid JSON object.",
        }]
        for image in images or []:
            content.append(self._image_content(image))
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "max_tokens": max_tokens,
            "stream": False,
        }
        last_error = None
        for attempt in range(self.max_retries):
            usage = None
            if self.before_request:
                self.before_request()
            try:
                response = self.session.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    timeout=self.timeout,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:500]}")
                response.raise_for_status()
                result = response.json()
                raw_usage = result.get("usage") or {}
                usage = {
                    "inputTokens": raw_usage.get("prompt_tokens"),
                    "outputTokens": raw_usage.get("completion_tokens"),
                    "cacheReadTokens": raw_usage.get("prompt_cache_hit_tokens"),
                }
                text = result["choices"][0]["message"]["content"]
                return json.loads(text)
            except (requests.RequestException, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                last_error = exc
                if isinstance(exc, requests.HTTPError) and exc.response is not None and 400 <= exc.response.status_code < 500:
                    break
                if attempt + 1 < self.max_retries:
                    time.sleep(2 ** attempt)
            finally:
                if self.after_request:
                    self.after_request(usage)
        raise RuntimeError(f"DeepSeek JSON request failed: {last_error}")
