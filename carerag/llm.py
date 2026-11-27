"""Thin LLM clients. Any of these can answer; pick with CARERAG_LLM or let `auto` choose.

auto order: Groq (GROQ_API_KEY) -> Gemini (GEMINI_API_KEY) -> local Ollama (if running)
            -> "extractive" (no LLM at all; see rag.py).
All clients use plain HTTP via `requests` so there is no SDK lock-in and every call is visible.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")


@dataclass
class LLM:
    name: str
    model: str

    def complete(self, system: str, user: str, temperature: float = 0.0, max_tokens: int = 500) -> str:
        if self.name == "groq":
            return _openai_style("https://api.groq.com/openai/v1/chat/completions",
                                 os.environ["GROQ_API_KEY"], self.model, system, user, temperature, max_tokens)
        if self.name == "gemini":
            return _gemini(self.model, system, user, temperature, max_tokens)
        if self.name == "ollama":
            return _ollama(self.model, system, user, temperature, max_tokens)
        raise ValueError(f"LLM backend '{self.name}' cannot complete text")


def _openai_style(url, key, model, system, user, temperature, max_tokens) -> str:
    resp = requests.post(url, timeout=60, headers={"Authorization": f"Bearer {key}"}, json={
        "model": model, "temperature": temperature, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _gemini(model, system, user, temperature, max_tokens) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    resp = requests.post(url, timeout=60, params={"key": os.environ["GEMINI_API_KEY"]}, json={
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}})
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def _ollama(model, system, user, temperature, max_tokens) -> str:
    resp = requests.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
        "model": model, "stream": False, "keep_alive": "30m",
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192, "seed": 7},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def ollama_available(model: str) -> bool:
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).json().get("models", [])
        return any(t["name"].split(":")[0] == model.split(":")[0] and
                   (":" not in model or t["name"] == model) for t in tags)
    except requests.RequestException:
        return False


def get_llm(choice: str | None = None) -> LLM:
    choice = (choice or os.getenv("CARERAG_LLM", "auto")).lower()
    groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    if choice == "groq" or (choice == "auto" and os.getenv("GROQ_API_KEY")):
        return LLM("groq", groq_model)
    if choice == "gemini" or (choice == "auto" and os.getenv("GEMINI_API_KEY")):
        return LLM("gemini", gemini_model)
    if choice == "ollama" or (choice == "auto" and ollama_available(ollama_model)):
        return LLM("ollama", ollama_model)
    return LLM("extractive", "none")
