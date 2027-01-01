"""Provider registry, named multi-account profiles (`0o600`), and live `/models` discovery.

Secrets are never written to `profiles.json`; API keys go through `keyring_store` (Linux Secret
Service via `secret-tool`) or environment variables.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

CLI_PROVIDERS: dict[str, dict[str, Any]] = {
    "codex": {"binary": "codex", "env_home": "CODEX_HOME", "protocol": "codex_app_server"},
    "claude": {"binary": "claude", "env_home": "CLAUDE_CONFIG_DIR", "protocol": "claude_stream_json"},
    "agy": {"binary": "agy", "env_home": "XDG_CONFIG_HOME", "protocol": "acp"},
    "opencode": {"binary": "opencode", "env_home": "XDG_CONFIG_HOME", "protocol": "acp"},
    "cursor": {"binary": "cursor-agent", "env_home": "XDG_CONFIG_HOME", "protocol": "cli"},
    "grok": {"binary": "grok", "env_home": "XDG_CONFIG_HOME", "protocol": "cli"},
    "kiro": {"binary": "kiro-cli", "env_home": "XDG_CONFIG_HOME", "protocol": "cli"},
    "pi": {"binary": "pi", "env_home": "XDG_CONFIG_HOME", "protocol": "cli"},
}

API_PRESETS: dict[str, dict[str, str]] = {
    "openai": {"base_url": "https://api.openai.com/v1", "env_key": "OPENAI_API_KEY"},
    "anthropic": {"base_url": "https://api.anthropic.com/v1", "env_key": "ANTHROPIC_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "env_key": "GEMINI_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "env_key": "GROQ_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "env_key": "OPENROUTER_API_KEY"},
    "ollama": {"base_url": "http://127.0.0.1:11434/v1", "env_key": ""},
    "lmstudio": {"base_url": "http://127.0.0.1:1234/v1", "env_key": ""},
    "llama_server": {"base_url": "http://127.0.0.1:11480/v1", "env_key": ""},
}

_NON_CHAT_MODEL_RE = re.compile(
    r"(?:^|[-_/:])(embed|embedding|tts|whisper|asr|transcribe|moderation|rerank|dall-e|imagen|bge|e5)(?:$|[-_/:])",
    re.IGNORECASE,
)


def default_profiles_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "seatbox" / "profiles.json"


@dataclass
class ProviderProfile:
    name: str
    provider: str
    kind: str = "cli"  # "cli" | "api"
    account: str = "default"
    model: str = ""
    base_url: str = ""
    effort: str = "low"
    fast_mode: bool = False
    mode_profile: str = "desktop"  # "desktop" | "realtime"
    cli_home: str = ""

    def account_env(self) -> dict[str, str]:
        """Return isolated env vars for named CLI accounts without altering global dotfiles."""
        if self.kind != "cli" or not self.cli_home:
            return {}
        spec = CLI_PROVIDERS.get(self.provider)
        if not spec:
            return {}
        return {str(spec["env_home"]): self.cli_home}


class ProfileStore:
    """Stores named multi-account provider profiles at `0o600` (zero API keys on disk)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_profiles_path()
        self._model_cache: dict[str, tuple[float, list[str]]] = {}

    def load(self) -> dict[str, ProviderProfile]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        out: dict[str, ProviderProfile] = {}
        for item in raw.get("profiles") or []:
            if isinstance(item, dict) and item.get("name") and item.get("provider"):
                out[str(item["name"])] = ProviderProfile(
                    name=str(item["name"]),
                    provider=str(item["provider"]).lower(),
                    kind=str(item.get("kind") or ("api" if item["provider"].lower() in API_PRESETS else "cli")),
                    account=str(item.get("account") or "default"),
                    model=str(item.get("model") or ""),
                    base_url=str(item.get("base_url") or ""),
                    effort=str(item.get("effort") or "low"),
                    fast_mode=bool(item.get("fast_mode", False)),
                    mode_profile=str(item.get("mode_profile") or "desktop"),
                    cli_home=str(item.get("cli_home") or ""),
                )
        return out

    def save(self, profiles: dict[str, ProviderProfile]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "profiles": [asdict(p) for p in profiles.values()]}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    def upsert(self, profile: ProviderProfile) -> ProviderProfile:
        if profile.kind == "cli" and profile.account != "default" and not profile.cli_home:
            home_root = self.path.parent / "accounts" / profile.provider / profile.account
            home_root.mkdir(parents=True, exist_ok=True)
            profile.cli_home = str(home_root)
        if profile.kind == "api" and not profile.base_url:
            preset = API_PRESETS.get(profile.provider)
            if preset:
                profile.base_url = preset["base_url"]
        profiles = self.load()
        profiles[profile.name] = profile
        self.save(profiles)
        return profile

    def remove(self, name: str) -> bool:
        profiles = self.load()
        if name not in profiles:
            return False
        del profiles[name]
        self.save(profiles)
        return True


def detect_available_providers() -> list[dict[str, Any]]:
    """Probe all supported CLI providers and API presets (zero network calls)."""
    out: list[dict[str, Any]] = []
    for name, spec in CLI_PROVIDERS.items():
        exe = shutil.which(spec["binary"])
        out.append({
            "name": name,
            "kind": "cli",
            "binary": spec["binary"],
            "installed": bool(exe),
            "path": exe or "",
            "protocol": spec["protocol"],
        })
    for name, spec in API_PRESETS.items():
        env_key = spec["env_key"]
        configured = bool(os.environ.get(env_key)) if env_key else True
        out.append({
            "name": name,
            "kind": "api",
            "base_url": spec["base_url"],
            "env_key": env_key,
            "configured": configured,
        })
    return out


def filter_chat_models(model_ids: list[str]) -> list[str]:
    """Filter out embedding/audio/moderation models while preserving order and deduplicating."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in model_ids:
        mid = str(raw or "").strip()
        if not mid or mid in seen or _NON_CHAT_MODEL_RE.search(mid):
            continue
        seen.add(mid)
        out.append(mid)
    return out


def fetch_openai_compatible_models(
    base_url: str,
    *,
    api_key: str = "",
    previous: list[str] | None = None,
    timeout_s: float = 4.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch `GET {base_url}/models`, filter non-chat IDs, and keep `previous` on failure."""
    url = base_url.rstrip("/")
    if not url.endswith("/models"):
        url += "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    own_client = client is None
    http = client or httpx.Client(timeout=timeout_s, trust_env=False)
    try:
        resp = http.get(url, headers=headers)
        if resp.status_code != 200:
            return {"ok": False, "models": list(previous or []), "error": f"http_{resp.status_code}"}
        data = resp.json()
        raw_items = data.get("data") if isinstance(data, dict) else []
        ids = [str(it.get("id") or "") for it in (raw_items or []) if isinstance(it, dict)]
        filtered = filter_chat_models(ids)
        return {"ok": True, "models": filtered, "fetched_at": round(time.time(), 1)}
    except Exception as exc:
        return {"ok": False, "models": list(previous or []), "error": f"{type(exc).__name__}:{exc}"}
    finally:
        if own_client:
            http.close()
