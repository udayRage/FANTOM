"""Optional language models, with the interface of PAMI.agent: ``chat(messages, system, maxTokens)`` and
``structured(messages, schema, system, maxTokens)``. A provider of PAMI can therefore be used as well.

ATFPM works without any of them. A remote model is used only after ``allowRemote``.
"""

import ipaddress
import json
import re
import urllib.parse
import urllib.request


class ProviderError(RuntimeError):
    """A language model could not be used, or gave no valid answer."""


def check(value, schema: dict, path: str = "$") -> list[str]:
    """The violations of the part of JSON Schema that ATFPM uses."""
    if "anyOf" in schema:
        found = [check(value, option, path) for option in schema["anyOf"]]
        return [] if not all(found) else [f"{path} matches none of the allowed forms"]
    kinds = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float),
             "null": type(None)}
    kind = schema["type"]
    if not isinstance(value, kinds[kind]) or isinstance(value, bool) and kind != "boolean":
        return [f"{path} must be of type {kind}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path} must be one of {schema['enum']}"]
    if kind == "object":
        properties = schema["properties"]
        return ([f"{path}.{name} is required" for name in schema["required"] if name not in value]
                + [f"{path}.{name} is not allowed" for name in value if name not in properties]
                + [p for name in value if name in properties for p in check(value[name], properties[name],
                                                                            f"{path}.{name}")])
    if kind == "array":
        return [p for i, item in enumerate(value) for p in check(item, schema["items"], f"{path}[{i}]")]
    return []


def firstJson(text: str):
    """The first JSON object in a text."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for match in re.finditer(r"\{", text):
        try:
            return json.JSONDecoder().raw_decode(text, match.start())[0]
        except json.JSONDecodeError:
            continue
    raise ValueError("the reply contains no JSON object")


class ModelProvider:
    """The interface of a language model; a subclass implements :meth:`chat`."""

    name, remote, repairs = "model", False, 2

    def chat(self, messages, system=None, maxTokens=4096) -> str:
        """The answer to a conversation, as text."""
        raise NotImplementedError

    def structured(self, messages, schema, system=None, maxTokens=4096) -> dict:
        """An object that satisfies ``schema``; an invalid answer is returned to the model at most twice."""
        messages = [*messages[:-1], messages[-1] | {"content": messages[-1]["content"] + (
            "\n\nAnswer with one JSON object only, which satisfies this JSON Schema:\n" + json.dumps(schema))}]
        for _ in range(self.repairs + 1):
            reply = self.chat(messages, system, maxTokens)
            try:
                value = firstJson(reply)
                problems = check(value, schema)
            except ValueError as error:
                problems = [str(error)]
            if not problems:
                return value
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": (
                "That answer is invalid: " + "; ".join(problems[:10]) + ". Answer with the corrected object only.")}]
        raise ProviderError(f"{self.name} gave no valid answer: {'; '.join(problems[:5])}")


class LocalProvider(ModelProvider):
    """Any server with the chat interface of OpenAI, such as llama.cpp or Ollama. It counts as remote unless its
    address is this computer."""

    def __init__(self, url: str = "http://127.0.0.1:8080", model: str = "default", apiKey: str | None = None,
                 timeout: float = 600):
        self.url, self.name, self.apiKey, self.timeout = url.rstrip("/").removesuffix("/v1"), model, apiKey, timeout
        host = urllib.parse.urlsplit(self.url).hostname or ""
        try:
            self.remote = not ipaddress.ip_address(host).is_loopback
        except ValueError:
            self.remote = host != "localhost"

    def chat(self, messages, system=None, maxTokens=4096):
        """The answer of the server to a conversation."""
        body = {"model": self.name, "max_tokens": maxTokens, "messages": (
            [{"role": "system", "content": system}] if system else []) + list(messages)}
        headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {self.apiKey}"} if self.apiKey else {})
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                return json.load(reply)["choices"][0]["message"]["content"] or ""
        except (OSError, ValueError, KeyError, IndexError) as error:
            raise ProviderError(f"{self.url} gave no answer: {error}") from error


class AnthropicProvider(ModelProvider):
    """Claude through the official SDK (``pip install anthropic``), with the credentials that the SDK finds."""

    remote = True

    def __init__(self, model: str = "claude-opus-5-6", effort: str = "medium", client=None):
        if client is None:
            try:
                import anthropic
            except ImportError as error:
                raise ProviderError("AnthropicProvider needs: pip install anthropic") from error
            client = anthropic.Anthropic()
        self.client, self.name, self.effort = client, model, effort

    def _ask(self, messages, system, maxTokens, form=None) -> str:
        more = {"system": system} if system else {}
        # if the model declines a request, the service answers with another model in the same call
        reply = self.client.beta.messages.create(
            model=self.name, max_tokens=max(maxTokens, 16000), messages=list(messages),
            output_config={"effort": self.effort} | ({"format": form} if form else {}),
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **more)
        if reply.stop_reason != "end_turn":
            raise ProviderError(f"{self.name} stopped with {reply.stop_reason}")
        return "".join(block.text for block in reply.content if block.type == "text")

    def chat(self, messages, system=None, maxTokens=4096):
        """The answer of Claude to a conversation."""
        return self._ask(messages, system, maxTokens)

    def structured(self, messages, schema, system=None, maxTokens=4096):
        """An object that satisfies ``schema``."""
        value = json.loads(self._ask(messages, system, maxTokens, {"type": "json_schema", "schema": schema}))
        if problems := check(value, schema):
            raise ProviderError(f"{self.name} gave an invalid answer: {'; '.join(problems[:5])}")
        return value
