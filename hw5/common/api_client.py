# -*- coding: utf-8 -*-
"""DeepSeek chat client: JSONL 日志、重试、线程安全。"""
import json
import os
import random
import threading
import time

import requests


class APIClient:
    def __init__(self, api_key, model="deepseek-chat",
                 log_path=None, timeout=180, max_retries=6,
                 base_url="https://api.deepseek.com/chat/completions",
                 jitter=(0.1, 0.5)):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.log_path = log_path
        self.jitter = jitter
        self._lock = threading.Lock()

    def _log(self, entry):
        if not self.log_path:
            return
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def chat(self, messages, temperature=0.3, max_tokens=None, note="", meta=None):
        """返回 {content, prompt_tokens, completion_tokens, latency_ms, retries}。"""
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "stream": False}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        headers = {"Authorization": "Bearer " + self.api_key,
                   "Content-Type": "application/json"}
        retries = 0
        t0 = time.time()
        if self.jitter:
            time.sleep(random.uniform(*self.jitter))
        while True:
            try:
                r = requests.post(self.base_url, headers=headers, json=payload,
                                  timeout=self.timeout)
                if r.status_code == 200:
                    j = r.json()
                    usage = j.get("usage", {})
                    content = j["choices"][0]["message"]["content"] or ""
                    latency = int((time.time() - t0) * 1000)
                    self._log({
                        "ts": round(time.time(), 3), "note": note, "meta": meta or {},
                        "temperature": temperature, "max_tokens": max_tokens,
                        "retries": retries, "latency_ms": latency,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "prompt_cache_hit_tokens": usage.get("prompt_cache_hit_tokens"),
                        "input_preview": json.dumps(messages, ensure_ascii=False)[:3000],
                        "output": content,
                    })
                    return {"content": content,
                            "prompt_tokens": usage.get("prompt_tokens", 0),
                            "completion_tokens": usage.get("completion_tokens", 0),
                            "latency_ms": latency, "retries": retries}
                # 4xx 请求错误直接抛；429/5xx 重试
                if r.status_code in (400, 401, 402, 403, 404, 413, 422):
                    self._log({"ts": round(time.time(), 3), "note": note + "#ERROR",
                               "meta": meta or {}, "status": r.status_code,
                               "body": r.text[:800]})
                    raise RuntimeError("API error %d: %s" % (r.status_code, r.text[:300]))
                retries += 1
                if retries > self.max_retries:
                    raise RuntimeError("API error %d after %d retries: %s"
                                       % (r.status_code, retries, r.text[:300]))
                time.sleep(min(60, 2 ** retries) + random.random() * 3)
            except requests.exceptions.Timeout:
                retries += 1
                if retries > self.max_retries:
                    raise RuntimeError("timeout after %d retries" % retries)
                time.sleep(min(60, 2 ** retries))
            except requests.exceptions.ConnectionError as e:
                retries += 1
                if retries > self.max_retries:
                    raise RuntimeError("connection error after %d retries: %s" % (retries, e))
                time.sleep(min(60, 2 ** retries) + random.random() * 3)
