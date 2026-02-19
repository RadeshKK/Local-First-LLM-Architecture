from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class OllamaClient:
    base_url: str = "http://localhost:11434"
    timeout_s: float = 120.0

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = self.base_url.rstrip("/") + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                body = f"Could not read error body: {e}"
            raise OllamaError(f"HTTP {e.code} from Ollama {path}: {body}") from e
        except socket.timeout as e:
            raise OllamaError(
                f"Timeout ({self.timeout_s}s) calling Ollama at {self.base_url}. "
                f"The request may be taking too long or Ollama is not responding."
            ) from e
        except urllib.error.URLError as e:
            raise OllamaError(
                f"Failed to reach Ollama at {self.base_url}: {e.reason if hasattr(e, 'reason') else str(e)}. "
                f"Is `ollama serve` running?"
            ) from e

    def chat(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        if system:
            messages = [{"role": "system", "content": system}] + list(messages)

        resp = self._post_json(
            "/api/chat",
            {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        msg = resp.get("message") or {}
        content = msg.get("content")
        if not isinstance(content, str):
            raise OllamaError(f"Unexpected /api/chat response shape: {resp}")
        return content

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
        num_predict: Optional[int] = None,
    ) -> str:
        opts: Dict[str, Any] = {"temperature": temperature}
        if num_predict is not None:
            opts["num_predict"] = num_predict
        resp = self._post_json(
            "/api/generate",
            {
                "model": model,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": opts,
            },
        )
        out = resp.get("response")
        if not isinstance(out, str):
            raise OllamaError(f"Unexpected /api/generate response shape: {resp}")
        return out

    def generate_stream(
        self,
        *,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
        num_predict: Optional[int] = None,
    ) -> Iterator[str]:
        """Stream generate response token by token. Avoids long-request timeouts."""
        url = self.base_url.rstrip("/") + "/api/generate"
        opts: Dict[str, Any] = {"temperature": temperature}
        if num_predict is not None:
            opts["num_predict"] = num_predict
        payload = {
            "model": model,
            "prompt": prompt,
            "system": system,
            "stream": True,
            "options": opts,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                for line in resp:
                    line = line.decode("utf-8").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("done") is True:
                        break
                    piece = obj.get("response")
                    if isinstance(piece, str) and piece:
                        yield piece
        except urllib.error.HTTPError as e:
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                body = str(e)
            raise OllamaError(f"HTTP {e.code} from Ollama /api/generate: {body}") from e
        except (urllib.error.URLError, socket.timeout) as e:
            raise OllamaError(
                f"Failed to reach Ollama at {self.base_url}: {e!s}"
            ) from e

    def embeddings(self, *, model: str, text: str) -> List[float]:
        resp = self._post_json(
            "/api/embeddings",
            {
                "model": model,
                "prompt": text,
            },
        )
        emb = resp.get("embedding")
        if not isinstance(emb, list) or not emb or not all(isinstance(x, (int, float)) for x in emb):
            raise OllamaError(
                "Embedding failed. If you're using Mistral for embeddings, try an embedding model like "
                "`nomic-embed-text` (recommended), or pass a different --embed-model."
            )
        return [float(x) for x in emb]

