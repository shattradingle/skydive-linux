"""Warm Headed Browser CDP/DOM Semantic Adapter.

Drives headed Chromium (inside isolated seats or explicit loopback CDP ports)
via compact semantic DOM snapshots and exact verified fill/click/select/navigate/wait
actions — eliminating pixel guessing and VLM turns on web tasks.

Security invariants:
  - Loopback-only CDP endpoints by default (`127.0.0.1`, `localhost`, `::1`).
  - Never reads or returns `<input type="password">` values in snapshots or readbacks.
  - Strict unique target enforcement: count > 1 returns `status="ambiguous"` with 0 clicks.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..policy import SecurityPolicy, is_loopback_host
from ..router import ActionContext
from ..timing import monotonic_ms

CDP_SUPPORTED_INTENTS: frozenset[str] = frozenset({
    "set_value",
    "activate",
    "ensure_checked",
    "select_option",
    "navigate",
    "wait_until",
    "read_value",
    "set_input_files",
})

_ALLOWED_CDP_SCHEMES: frozenset[str] = frozenset({"http", "https", "ws", "wss"})
_ALLOWED_NAV_SCHEMES: frozenset[str] = frozenset({"http", "https", "about"})

_PROTECTED_JS = r"""(el) => {
  const labels = Array.from(el.labels || [], n => n.textContent || '');
  const hints = [el.type, el.autocomplete, el.name, el.id, el.placeholder,
                 el.getAttribute('aria-label'), ...labels].join(' ');
  return /password|passwd|passcode|(?:^|[^a-z])(?:2fa|t?otp)(?:$|[^a-z])|verification[ _-]?code|one[ _-]?time[ _-]?code/i.test(hints);
}"""

_DOM_SNAPSHOT_JS = r"""(opts) => {
  const protectedField = """ + _PROTECTED_JS + r""";
  const maxElements = Math.max(1, opts.maxElements || 120);
  const includeHidden = !!opts.includeHidden;
  const elements = [];
  let truncated = false;
  let nextId = 1;

  const isVisible = (el) => {
    if (includeHidden) return true;
    if (el.hidden) return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden') return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 || rect.height > 0;
  };

  const getRole = (el) => {
    const explicit = (el.getAttribute('role') || '').trim().toLowerCase();
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'button') return 'button';
    if (tag === 'a' && el.hasAttribute('href')) return 'link';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'input') {
      const t = (el.getAttribute('type') || 'text').toLowerCase();
      if (t === 'checkbox') return 'checkbox';
      if (t === 'radio') return 'radio';
      if (t === 'button' || t === 'submit' || t === 'reset') return 'button';
      if (t === 'range') return 'slider';
      return 'textbox';
    }
    return tag;
  };

  const getName = (el) => {
    const aria = (el.getAttribute('aria-label') || '').trim();
    if (aria) return aria;
    const labelledBy = (el.getAttribute('aria-labelledby') || '').trim();
    if (labelledBy) {
      const parts = labelledBy.split(/\s+/).map(id => {
        const root = el.getRootNode();
        const ref = root && root.getElementById ? root.getElementById(id) : document.getElementById(id);
        return ref ? (ref.textContent || '').trim() : '';
      }).filter(Boolean);
      if (parts.length) return parts.join(' ');
    }
    if (el.labels && el.labels.length > 0) {
      const lbl = Array.from(el.labels).map(l => (l.textContent || '').trim()).filter(Boolean).join(' ');
      if (lbl) return lbl;
    }
    const tag = el.tagName.toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      const ph = (el.getAttribute('placeholder') || el.getAttribute('name') || el.id || '').trim();
      if (ph) return ph;
    }
    return (el.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 80);
  };

  const isInteractive = (el) => {
    const tag = el.tagName.toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || tag === 'button') return true;
    if (tag === 'a' && el.hasAttribute('href')) return true;
    const role = (el.getAttribute('role') || '').trim().toLowerCase();
    return ['button', 'link', 'textbox', 'checkbox', 'switch', 'radio', 'combobox', 'menuitem', 'tab', 'option', 'slider'].includes(role);
  };

  const walk = (root, inShadow) => {
    const nodes = root.querySelectorAll ? root.querySelectorAll('*') : [];
    for (const el of nodes) {
      if (elements.length >= maxElements) {
        truncated = true;
        return;
      }
      if (isInteractive(el) && isVisible(el)) {
        const tag = el.tagName.toLowerCase();
        const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : '';
        const isProtected = protectedField(el);
        const entry = {
          dom_id: nextId++,
          tag,
          role: getRole(el),
          name: getName(el),
          id: el.id || '',
          type: inputType,
          disabled: !!el.disabled || el.getAttribute('aria-disabled') === 'true',
          protected: isProtected,
          in_shadow: !!inShadow,
        };
        if (isProtected) {
          entry.value = '<protected>';
        } else if (tag === 'input' && (inputType === 'checkbox' || inputType === 'radio')) {
          entry.checked = !!el.checked;
        } else if (tag === 'input' || tag === 'textarea') {
          entry.value = String(el.value || '').slice(0, 120);
        } else if (tag === 'select') {
          entry.value = String(el.value || '');
        }
        elements.push(entry);
      }
      if (el.shadowRoot) {
        walk(el.shadowRoot, true);
      }
    }
  };

  walk(document, false);
  return {
    url: window.location.href,
    title: document.title || '',
    elements,
    truncated,
  };
}"""


def validate_cdp_url(cdp_url: str, *, allow_remote: bool = False) -> tuple[bool, str]:
    """Ensure CDP endpoint is loopback-only unless explicitly authorized."""
    raw = (cdp_url or "").strip()
    if not raw:
        return False, "empty_cdp_url"
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in _ALLOWED_CDP_SCHEMES or not parsed.hostname:
        return False, f"invalid_cdp_url:{raw}"
    if not allow_remote and not is_loopback_host(parsed.hostname):
        return False, f"non_loopback_cdp_blocked:{parsed.hostname}"
    return True, ""


def _normalize_cdp_url(cdp_url: str) -> str:
    return cdp_url.strip().rstrip("/")


class BrowserCdpAdapter:
    """ActionRouter adapter for warm headed Chromium via Playwright CDP."""

    name: str = "browser_cdp"

    def __init__(
        self,
        *,
        default_cdp_url: str | None = None,
        allow_remote_cdp: bool = False,
        connect_timeout_ms: int = 2500,
        action_timeout_ms: int = 3000,
        policy: SecurityPolicy | None = None,
        allowed_upload_roots: tuple[str | Path, ...] | None = None,
    ) -> None:
        self.default_cdp_url = default_cdp_url
        self.allow_remote_cdp = allow_remote_cdp
        self.connect_timeout_ms = int(connect_timeout_ms)
        self.action_timeout_ms = int(action_timeout_ms)
        self.policy = policy or SecurityPolicy()
        self.allowed_upload_roots = allowed_upload_roots
        self._pw_cm: Any = None
        self._pw: Any = None
        self._browsers: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> BrowserCdpAdapter:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        async with self._lock:
            for browser in list(self._browsers.values()):
                with contextlib.suppress(Exception):
                    await browser.close()
            self._browsers.clear()
            if self._pw_cm is not None:
                with contextlib.suppress(Exception):
                    await self._pw_cm.__aexit__(None, None, None)
                self._pw_cm = None
                self._pw = None

    def _resolve_cdp_url(self, intent: dict[str, Any], ctx: ActionContext) -> str:
        seat = getattr(ctx.runtime, "seat", None)
        if seat is not None:
            port = getattr(seat, "cdp_port", None)
            return f"http://127.0.0.1:{int(port)}" if port else ""
        return str(ctx.cdp_url or self.default_cdp_url or "").strip()

    def supports(self, intent: dict[str, Any], ctx: ActionContext) -> bool:
        kind = str(intent.get("type") or "").strip().lower()
        if kind not in CDP_SUPPORTED_INTENTS:
            return False
        if intent.get("element_id") is not None or intent.get("app") or ctx.app_filter:
            return False
        # Do not intercept pure pixel/canvas visual_target intents that carry no DOM selector/target
        if intent.get("visual_target") and not (intent.get("selector") or intent.get("target") or intent.get("name")):
            return False
        return bool(self._resolve_cdp_url(intent, ctx))

    async def _ensure_browser(self, cdp_url: str) -> tuple[Any | None, str]:
        norm = _normalize_cdp_url(cdp_url)
        async with self._lock:
            existing = self._browsers.get(norm)
            if existing is not None:
                try:
                    if existing.is_connected():
                        return existing, ""
                except Exception as exc:
                    logging.getLogger(__name__).debug("Cached CDP connection unavailable (%s)", type(exc).__name__)
                self._browsers.pop(norm, None)

            if self._pw is None:
                try:
                    from playwright.async_api import async_playwright
                except ImportError as exc:
                    return None, f"playwright_unavailable:{exc}"
                self._pw_cm = async_playwright()
                self._pw = await self._pw_cm.__aenter__()

            try:
                browser = await self._pw.chromium.connect_over_cdp(norm, timeout=self.connect_timeout_ms)
            except Exception as exc:
                return None, f"cdp_connect_failed:{type(exc).__name__}:{exc}"
            self._browsers[norm] = browser
            return browser, ""

    async def _pick_page(
        self,
        cdp_url: str,
        *,
        page_index: int | None = None,
        url_contains: str | None = None,
    ) -> tuple[Any | None, str]:
        browser, err = await self._ensure_browser(cdp_url)
        if browser is None:
            return None, err
        pages: list[Any] = []
        for context in browser.contexts:
            for p in context.pages:
                if not str(getattr(p, "url", "") or "").startswith("devtools://"):
                    pages.append(p)
        if not pages:
            return None, "no_browser_page_open"
        if url_contains:
            needle = url_contains.lower()
            for p in pages:
                if needle in str(getattr(p, "url", "") or "").lower():
                    return p, ""
            return None, f"no_page_matching:{url_contains}"
        if page_index is not None:
            if 0 <= page_index < len(pages):
                return pages[page_index], ""
            return None, f"page_index_out_of_range:{page_index}"
        return pages[0], ""

    async def predicate_state(self, cdp_url: str, predicate: str, spec: dict[str, Any]) -> dict[str, Any]:
        """Check the live page. A compact DOM snapshot cannot establish absence."""
        page, _ = await self._pick_page(cdp_url, page_index=spec.get("page_index"), url_contains=spec.get("url_contains"))
        if page is None:
            return {"ok": False}
        if predicate in ("dom_selector_present", "dom_selector_absent"):
            selector = (spec.get("selector") or spec.get("target") or spec.get("name")).strip()
            locator = page.locator(selector)
            if spec.get("predicate") == "selector_visible" or spec.get("expect_predicate") == "selector_visible":
                locator = locator.filter(visible=True)
            return {"selectors": {selector: await locator.count() > 0}}
        if predicate == "dom_text_contains":
            needle = spec.get("text", spec.get("value"))
            found = await page.evaluate("s => document.body?.innerText.includes(s) ?? false", needle)
            return {"text": needle if found else ""}
        return {"url": page.url}

    async def snapshot_dom(
        self,
        cdp_url: str,
        *,
        max_elements: int = 120,
        max_chars: int = 4000,
        include_hidden: bool = False,
        page_index: int | None = None,
        url_contains: str | None = None,
    ) -> dict[str, Any]:
        """Return a compact, password-safe semantic DOM snapshot capped for LLM budgets."""
        ok_url, url_err = validate_cdp_url(cdp_url, allow_remote=self.allow_remote_cdp)
        if not ok_url:
            return {"ok": False, "status": "blocked", "error": url_err, "planner_calls": 0, "image_bytes": 0}
        page, perr = await self._pick_page(cdp_url, page_index=page_index, url_contains=url_contains)
        if page is None:
            return {"ok": False, "status": "unavailable", "error": perr, "planner_calls": 0, "image_bytes": 0}
        try:
            raw = await page.evaluate(
                _DOM_SNAPSHOT_JS,
                {"maxElements": int(max_elements), "includeHidden": bool(include_hidden)},
            )
        except Exception as exc:
            return {"ok": False, "status": "unavailable", "error": f"dom_eval_failed:{exc}", "planner_calls": 0, "image_bytes": 0}

        elements: list[dict[str, Any]] = list(raw.get("elements") or [])
        lines: list[str] = []
        used_chars = 0
        text_truncated = False
        for el in elements:
            parts = [f"[{el['dom_id']}] {el['role']}"]
            if el.get("name"):
                parts.append(f'"{el["name"]}"')
            if el.get("protected"):
                parts.append("val=<protected>")
            elif "checked" in el:
                parts.append(f"checked={str(el['checked']).lower()}")
            elif el.get("value"):
                parts.append(f"val={el['value']!r}")
            flags: list[str] = []
            if el.get("disabled"):
                flags.append("disabled")
            if el.get("in_shadow"):
                flags.append("shadow")
            if flags:
                parts.append(f"({','.join(flags)})")
            line = " ".join(parts)
            if used_chars + len(line) + 1 > max_chars:
                text_truncated = True
                break
            lines.append(line)
            used_chars += len(line) + 1

        return {
            "ok": True,
            "status": "ok",
            "url": raw.get("url", ""),
            "title": raw.get("title", ""),
            "count": len(elements),
            "truncated": bool(raw.get("truncated")) or text_truncated,
            "elements": elements,
            "text": "\n".join(lines),
            "planner_calls": 0,
            "image_bytes": 0,
        }

    @staticmethod
    def _build_candidates(root: Any, *, role: str, target: str, exact: bool, kind: str) -> list[Any]:
        candidates: list[Any] = []
        if role:
            candidates.append(root.get_by_role(role, name=target, exact=exact))
            if exact:
                candidates.append(root.get_by_role(role, name=target, exact=False))
        elif kind == "set_input_files":
            candidates.extend([
                root.get_by_label(target, exact=True),
                root.get_by_label(target, exact=False),
                root.locator(f'input[type="file"][name="{target}"]'),
            ])
        elif kind in ("set_value", "read_value"):
            candidates.extend([
                root.get_by_label(target, exact=True),
                root.get_by_role("textbox", name=target, exact=True),
                root.get_by_placeholder(target, exact=True),
                root.get_by_label(target, exact=False),
            ])
        elif kind == "ensure_checked":
            candidates.extend([
                root.get_by_role("checkbox", name=target, exact=True),
                root.get_by_role("switch", name=target, exact=True),
                root.get_by_label(target, exact=True),
                root.get_by_role("checkbox", name=target, exact=False),
            ])
        elif kind == "select_option":
            candidates.extend([
                root.get_by_role("combobox", name=target, exact=True),
                root.get_by_label(target, exact=True),
                root.get_by_role("combobox", name=target, exact=False),
            ])
        else:  # activate
            candidates.extend([
                root.get_by_role("button", name=target, exact=True),
                root.get_by_role("link", name=target, exact=True),
                root.get_by_role("menuitem", name=target, exact=True),
                root.get_by_role("tab", name=target, exact=True),
                root.get_by_role("button", name=target, exact=False),
            ])
        return candidates

    @staticmethod
    def _same_origin_child_frames(page: Any) -> list[Any]:
        main_url = urlparse(str(getattr(page, "url", "") or ""))
        main_origin = (main_url.scheme.lower(), (main_url.hostname or "").lower(), main_url.port)
        out: list[Any] = []
        for fr in list(getattr(page, "frames", []) or [])[1:]:
            fu = urlparse(str(getattr(fr, "url", "") or ""))
            # Allow srcdoc/about:blank same-origin child iframes and exact origin matches
            if fu.scheme.lower() == "about" or (fu.scheme.lower(), (fu.hostname or "").lower(), fu.port) == main_origin:
                out.append(fr)
        return out

    async def _resolve_in_root(
        self,
        root: Any,
        *,
        selector: str,
        role: str,
        target: str,
        exact: bool,
        kind: str,
    ) -> tuple[Any | None, str, str, int]:
        if selector:
            loc = root.locator(selector)
            cnt = await loc.count()
            if cnt == 0:
                return None, "absent", f"selector_not_found:{selector}", 0
            if cnt > 1:
                return None, "ambiguous", f"selector_ambiguous:{selector}:count={cnt}", cnt
            return loc, "ok", "", 1

        for cand in self._build_candidates(root, role=role, target=target, exact=exact, kind=kind):
            cnt = await cand.count()
            if cnt == 1:
                return cand, "ok", "", 1
            if cnt > 1:
                return None, "ambiguous", f"target_ambiguous:{target}:count={cnt}", cnt
        return None, "absent", f"target_not_found:{target}", 0

    async def _resolve_unique_locator(
        self,
        page: Any,
        intent: dict[str, Any],
        *,
        kind: str,
    ) -> tuple[Any | None, str, str, int]:
        """Resolve a strictly unique Playwright locator (piercing Shadow DOM and same-origin iframes)."""
        selector = str(intent.get("selector") or "").strip()
        role = str(intent.get("role") or "").strip().lower()
        target = str(intent.get("target") or intent.get("name") or "").strip()
        exact = bool(intent.get("exact", True))
        frame_sel = str(intent.get("frame") or intent.get("iframe") or "").strip()

        if not selector and not target:
            return None, "failed", f"{kind}_requires_selector_or_target", 0

        # Explicit iframe selector requested
        if frame_sel:
            floc = page.frame_locator(frame_sel)
            return await self._resolve_in_root(floc, selector=selector, role=role, target=target, exact=exact, kind=kind)

        # 1. Try top-level document (Playwright automatically pierces open Shadow DOM)
        loc, st, err, cnt = await self._resolve_in_root(
            page, selector=selector, role=role, target=target, exact=exact, kind=kind,
        )
        if loc is not None or st == "ambiguous":
            return loc, st, err, cnt

        # 2. Fall back to scanning same-origin child iframes (preserving strict uniqueness!)
        frame_hits: list[Any] = []
        total_cnt = 0
        for fr in self._same_origin_child_frames(page):
            fl, fst, ferr, fcnt = await self._resolve_in_root(
                fr, selector=selector, role=role, target=target, exact=exact, kind=kind,
            )
            if fst == "ambiguous":
                return None, "ambiguous", ferr, fcnt
            if fl is not None:
                frame_hits.append(fl)
                total_cnt += fcnt
        if len(frame_hits) == 1:
            return frame_hits[0], "ok", "", 1
        if len(frame_hits) > 1:
            return None, "ambiguous", f"iframe_target_ambiguous:{selector or target}:count={total_cnt}", total_cnt

        return None, "absent", err or f"target_not_found:{selector or target}", 0

    @staticmethod
    async def _inspect_element(loc: Any) -> dict[str, Any]:
        return await loc.evaluate(
            """el => {
              const tag = (el.tagName || '').toLowerCase();
              const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : '';
              const isProtected = (""" + _PROTECTED_JS + """)(el);
              const disabled = !!el.disabled || el.getAttribute('aria-disabled') === 'true';
              return { tag, inputType, isProtected, disabled };
            }"""
        )

    async def execute(self, intent: dict[str, Any], ctx: ActionContext) -> dict[str, Any]:
        if any(key in intent for key in ("cdp_url", "allowed_roots", "allow_protected")):
            return {"ok": False, "status": "blocked", "error": "policy_denied:client_override"}
        allowed, reason = self.policy.check_action(str(intent.get("type") or ""))
        if not allowed:
            return {"ok": False, "status": "blocked", "error": f"policy_denied:{reason}"}
        cdp_url = self._resolve_cdp_url(intent, ctx)
        if not cdp_url:
            return {"ok": False, "status": "unsupported", "error": "no_cdp_url", "planner_calls": 0, "image_bytes": 0}

        ok_url, url_err = validate_cdp_url(cdp_url, allow_remote=self.allow_remote_cdp)
        if not ok_url:
            return {"ok": False, "status": "blocked", "error": url_err, "planner_calls": 0, "image_bytes": 0}

        page, perr = await self._pick_page(
            cdp_url,
            page_index=intent.get("page_index"),
            url_contains=intent.get("url_contains"),
        )
        if page is None:
            return {"ok": False, "status": "unavailable", "error": perr, "planner_calls": 0, "image_bytes": 0}

        kind = str(intent.get("type") or "").strip().lower()
        timeout_ms = int(intent.get("timeout_ms") or self.action_timeout_ms)

        if kind == "navigate":
            return await self._exec_navigate(page, intent, timeout_ms)
        if kind == "wait_until":
            return await self._exec_wait_until(page, intent, timeout_ms)

        if kind == "set_input_files":
            raw_files = intent.get("files") if "files" in intent else intent.get("path")
            file_list = [raw_files] if isinstance(raw_files, (str, Path)) else list(raw_files or [])
            if not file_list:
                return {"ok": False, "status": "failed", "error": "set_input_files_requires_files", "planner_calls": 0, "image_bytes": 0}
            resolved_paths: list[str] = []
            for fp in file_list:
                if str(fp) != str(fp).strip():
                    return {"ok": False, "status": "blocked", "error": "invalid_upload_path"}
                resolved = Path(fp).expanduser().resolve()
                ok_f, err_f = self.policy.check_upload_file(resolved, allowed_roots=self.allowed_upload_roots)
                if not ok_f:
                    return {
                        "ok": False,
                        "status": "blocked",
                        "error": f"policy_denied:{err_f}",
                        "evidence": {"policy_denied": True},
                        "planner_calls": 0,
                        "image_bytes": 0,
                    }
                resolved_paths.append(str(resolved))

            loc, lstat, lerr, count = await self._resolve_unique_locator(page, intent, kind=kind)
            if loc is None:
                return {
                    "ok": False,
                    "status": lstat,
                    "error": lerr,
                    "evidence": {"match_count": count},
                    "planner_calls": 0,
                    "image_bytes": 0,
                }
            meta = await self._inspect_element(loc)
            if meta.get("tag") != "input" or meta.get("inputType") != "file":
                return {
                    "ok": False,
                    "status": "unsupported",
                    "error": f"not_a_file_input:{meta.get('tag')}[type={meta.get('inputType')}]",
                    "planner_calls": 0,
                    "image_bytes": 0,
                }
            await loc.set_input_files(resolved_paths, timeout=timeout_ms)
            attached_names = await loc.evaluate("el => Array.from(el.files || []).map(f => f.name)")
            expected_names = [Path(p).name for p in resolved_paths]
            matched = attached_names == expected_names
            return {
                "ok": matched,
                "status": "verified" if matched else "failed",
                "evidence": {"attached_files": attached_names, "count": len(attached_names)},
                "error": "" if matched else f"file_attach_mismatch:{attached_names}",
                "planner_calls": 0,
                "image_bytes": 0,
            }

        loc, lstat, lerr, count = await self._resolve_unique_locator(page, intent, kind=kind)
        if loc is None:
            return {
                "ok": False,
                "status": lstat,
                "error": lerr,
                "evidence": {"match_count": count},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        try:
            meta = await self._inspect_element(loc)
        except Exception as exc:
            return {"ok": False, "status": "failed", "error": f"inspect_failed:{exc}", "planner_calls": 0, "image_bytes": 0}

        if kind == "read_value":
            if meta.get("isProtected"):
                return {
                    "ok": False,
                    "status": "protected",
                    "error": "protected_password_field",
                    "evidence": {"protected": True},
                    "planner_calls": 0,
                    "image_bytes": 0,
                }
            val = await loc.input_value(timeout=timeout_ms)
            return {
                "ok": True,
                "status": "verified",
                "evidence": {"value": val, "char_count": len(val)},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if meta.get("disabled"):
            return {
                "ok": False,
                "status": "blocked",
                "error": "target_disabled",
                "evidence": {"disabled": True},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if kind == "set_value":
            val = str(intent.get("value", ""))
            if meta.get("isProtected"):
                return {
                    "ok": False,
                    "status": "protected",
                    "error": "protected_password_field",
                    "evidence": {"protected": True},
                    "planner_calls": 0,
                    "image_bytes": 0,
                }
            await loc.fill(val, timeout=timeout_ms)
            actual = await loc.input_value(timeout=timeout_ms)
            used_controlled_dispatch = False
            if actual != val or bool(intent.get("dispatch_events", False)):
                # React / controlled-input fallback: invoke native prototype value setter + bubble input/change events
                await loc.evaluate(
                    """(el, v) => {
                      const proto = el.tagName === 'TEXTAREA'
                        ? window.HTMLTextAreaElement.prototype
                        : window.HTMLInputElement.prototype;
                      const desc = Object.getOwnPropertyDescriptor(proto, 'value');
                      if (desc && desc.set) desc.set.call(el, v);
                      else el.value = v;
                      el.dispatchEvent(new Event('input', { bubbles: true }));
                      el.dispatchEvent(new Event('change', { bubbles: true }));
                    }""",
                    val,
                )
                used_controlled_dispatch = True
                actual = await loc.input_value(timeout=timeout_ms)
            matched = actual == val
            return {
                "ok": matched,
                "status": "verified" if matched else "failed",
                "evidence": {
                    "exact_value_match": matched,
                    "char_count": len(actual),
                    "controlled_dispatch": used_controlled_dispatch,
                },
                "error": "" if matched else f"value_readback_mismatch:got_len={len(actual)}",
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if kind == "activate":
            # Successful dispatch alone cannot prove that the intended element got the click.
            # Keep the observer off the DOM so page re-renders cannot copy its state.
            observer = await loc.evaluate_handle("""element => {
                let seen = false;
                const receive = event => { if (event.isTrusted) seen = true; };
                element.addEventListener("click", receive, true);
                return {
                    seen: () => seen,
                    close: () => element.removeEventListener("click", receive, true)
                };
            }""", timeout=timeout_ms)
            observed = False
            try:
                await loc.click(timeout=timeout_ms)
                # A navigation can destroy this execution context before readback.
                with contextlib.suppress(Exception):
                    observed = await observer.evaluate("o => o.seen()")
            finally:
                with contextlib.suppress(Exception):
                    await observer.evaluate("o => o.close()")
                with contextlib.suppress(Exception):
                    await observer.dispose()
            return {
                "ok": True,
                "status": "verified" if observed and not intent.get("expect_predicate") else "completed_unverified",
                "evidence": {"activated": True, "click_observed": observed, "tag": meta.get("tag", "")},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if kind == "ensure_checked":
            want = bool(intent.get("checked", True))
            before = await loc.is_checked(timeout=timeout_ms)
            if before == want:
                return {
                    "ok": True,
                    "status": "verified",
                    "evidence": {"checked_state": before, "already_satisfied": True},
                    "planner_calls": 0,
                    "image_bytes": 0,
                }
            if want:
                await loc.check(timeout=timeout_ms)
            else:
                await loc.uncheck(timeout=timeout_ms)
            after = await loc.is_checked(timeout=timeout_ms)
            matched = after == want
            return {
                "ok": matched,
                "status": "verified" if matched else "failed",
                "evidence": {"checked_state": after, "already_satisfied": False},
                "error": "" if matched else f"checked_readback_mismatch:expected={want},got={after}",
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if kind == "select_option":
            opt = intent.get("option")
            idx = intent.get("index")
            if idx is not None:
                selected_vals = await loc.select_option(index=int(idx), timeout=timeout_ms)
            else:
                opt_s = str(opt)
                try:
                    selected_vals = await loc.select_option(value=opt_s, timeout=timeout_ms)
                except Exception:
                    selected_vals = await loc.select_option(label=opt_s, timeout=timeout_ms)
            readback = await loc.evaluate(
                """el => {
                  const i = el.selectedIndex;
                  const o = (i >= 0 && el.options && el.options[i]) ? el.options[i] : null;
                  return { value: String(el.value || ''), label: o ? String(o.text || '').trim() : '', index: i };
                }"""
            )
            ok_sel = bool(selected_vals) and (
                (idx is not None and readback["index"] == int(idx))
                or (opt is not None and str(opt) in (readback["value"], readback["label"]))
            )
            return {
                "ok": ok_sel,
                "status": "verified" if ok_sel else "failed",
                "evidence": {"selected_value": readback["value"], "selected_label": readback["label"], "selected_index": readback["index"]},
                "error": "" if ok_sel else "select_readback_mismatch",
                "planner_calls": 0,
                "image_bytes": 0,
            }

        return {"ok": False, "status": "unsupported", "error": f"unsupported_cdp_intent:{kind}", "planner_calls": 0, "image_bytes": 0}

    async def _exec_navigate(self, page: Any, intent: dict[str, Any], timeout_ms: int) -> dict[str, Any]:
        url = str(intent.get("url") or "").strip()
        parsed = urlparse(url)
        if parsed.scheme.lower() not in _ALLOWED_NAV_SCHEMES:
            return {
                "ok": False,
                "status": "blocked",
                "error": f"disallowed_navigation_scheme:{parsed.scheme or 'none'}",
                "planner_calls": 0,
                "image_bytes": 0,
            }
        ok_dom, dom_err = self.policy.check_domain(url)
        if not ok_dom:
            return {
                "ok": False,
                "status": "blocked",
                "error": dom_err,
                "evidence": {"policy_denied": True},
                "planner_calls": 0,
                "image_bytes": 0,
            }
        wait_until = str(intent.get("wait_until") or "domcontentloaded")
        try:
            await page.goto(url, wait_until=wait_until, timeout=timeout_ms)
        except Exception as exc:
            return {"ok": False, "status": "failed", "error": f"navigate_failed:{exc}", "planner_calls": 0, "image_bytes": 0}
        return {
            "ok": True,
            "status": "verified",
            "evidence": {"url": page.url, "title": await page.title()},
            "planner_calls": 0,
            "image_bytes": 0,
        }

    async def _exec_wait_until(self, page: Any, intent: dict[str, Any], timeout_ms: int) -> dict[str, Any]:
        pred = str(intent.get("predicate") or "").strip().lower()
        t0 = monotonic_ms()
        if pred == "selector_visible":
            sel = str(intent.get("selector") or "").strip()
            target = str(intent.get("target") or "").strip()
            loc = page.locator(sel) if sel else page.get_by_role(str(intent.get("role") or "button"), name=target)
            try:
                await loc.first.wait_for(state="visible", timeout=timeout_ms)
            except Exception as exc:
                return {"ok": False, "status": "failed", "error": f"wait_selector_timeout:{exc}", "planner_calls": 0, "image_bytes": 0}
            return {
                "ok": True,
                "status": "verified",
                "evidence": {"predicate": pred, "waited_ms": round(monotonic_ms() - t0, 2)},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if pred == "url_matches":
            pattern = str(intent.get("pattern") or intent.get("value") or "").strip()
            if not pattern:
                return {"ok": False, "status": "failed", "error": "url_matches_requires_pattern", "planner_calls": 0, "image_bytes": 0}
            deadline = monotonic_ms() + timeout_ms
            while monotonic_ms() <= deadline:
                cur_url = str(page.url or "")
                if pattern in cur_url or re.search(pattern, cur_url):
                    return {
                        "ok": True,
                        "status": "verified",
                        "evidence": {"predicate": pred, "url": cur_url, "waited_ms": round(monotonic_ms() - t0, 2)},
                        "planner_calls": 0,
                        "image_bytes": 0,
                    }
                await asyncio.sleep(0.025)
            return {
                "ok": False,
                "status": "failed",
                "error": f"url_matches_timeout:{pattern}:current={page.url}",
                "planner_calls": 0,
                "image_bytes": 0,
            }

        if pred == "text_present":
            needle = str(intent.get("text") or intent.get("value") or "").strip()
            if not needle:
                return {"ok": False, "status": "failed", "error": "text_present_requires_text", "planner_calls": 0, "image_bytes": 0}
            try:
                await page.get_by_text(needle).first.wait_for(state="visible", timeout=timeout_ms)
            except Exception as exc:
                return {"ok": False, "status": "failed", "error": f"text_present_timeout:{exc}", "planner_calls": 0, "image_bytes": 0}
            return {
                "ok": True,
                "status": "verified",
                "evidence": {"predicate": pred, "text": needle, "waited_ms": round(monotonic_ms() - t0, 2)},
                "planner_calls": 0,
                "image_bytes": 0,
            }

        return {"ok": False, "status": "unsupported", "error": f"unsupported_wait_predicate:{pred}", "planner_calls": 0, "image_bytes": 0}
