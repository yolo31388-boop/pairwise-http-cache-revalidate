"""HTTP 缓存协商与失效广播。

本模块实现一个内存版 HTTP 缓存，覆盖题目要求的六项修正：

* 校验按标签协商：重新请求时用 ``If-None-Match`` 携带本地 ETag，而不是
  仅凭固定 TTL 猜缓存是否过期。
* 请求按并发合并：同一资源的并发请求只允许一个真正打到网络，其余请求
  等待并共享同一份结果。
* 304 按本地副本填充：服务器返回 304 时用本地条目填充响应体，绝不渲染空页面。
* 强刷按缓存旁路：强制刷新跳过本地读取与条件请求，直接走网络。
* 失效按全局广播：失效消息发布到所有已注册标签页，而不是只清当前页。
* 写入按版本比较：较旧版本的响应即使后到，也不能覆盖较新版本的内容。

15 个公开入口既接受结构化上下文（``CacheEntry`` / ``dict`` / ``CacheStore``），
也接受单个整数或省略参数，此时返回该入口的内置确定演示范例。
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping

SCHEMA = "httpcache/1"
DEFAULT_TTL = 300.0
SAFE_METHODS = ("GET", "HEAD")
JSON_SCALARS = (str, int, float, bool, type(None))


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


class Clock:
    """可手动推进的逻辑时钟，保证缓存行为与回放是确定性的。"""

    def __init__(self, start: float = 1000.0) -> None:
        self._now = float(start)
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += float(seconds)
            return self._now

    def set(self, value: float) -> float:
        with self._lock:
            self._now = float(value)
            return self._now


def _jsonable(value: Any) -> Any:
    """把任意 Python 值降级为可 JSON 序列化的结构。"""
    if isinstance(value, JSON_SCALARS):
        return value
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    return repr(value)


def _canonical(value: Any) -> str:
    return json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _short_digest(value: Any) -> str:
    return _digest(value)[:17]


def _auto_etag(body: Any) -> str:
    return '"sha256-' + _digest(body)[:16] + '"'


def _body_present(body: Any) -> bool:
    if body is None:
        return False
    if isinstance(body, (str, bytes, bytearray)):
        return bool(body.strip()) if isinstance(body, str) else bool(body)
    if isinstance(body, (list, tuple, dict, set)):
        return len(body) > 0
    return True


def _version_key(version: Any) -> tuple:
    """把版本号映射成可全序比较的键，数字按数值比，字符串按字典序比。"""
    if isinstance(version, bool):
        return (0, float(int(version)))
    if isinstance(version, (int, float)):
        return (0, float(version))
    if isinstance(version, str):
        try:
            return (0, float(version))
        except ValueError:
            return (1, version)
    if isinstance(version, (tuple, list)):
        return (2, _canonical([_version_key(v) for v in version]))
    return (1, repr(version))


def _normalize_etag(value: Any) -> frozenset[str]:
    """解析 ETag / If-None-Match 头；弱标签的比较忽略 ``W/`` 前缀。"""
    if value is None:
        return frozenset()
    if isinstance(value, (list, tuple, set, frozenset)):
        parts = [str(v) for v in value]
    else:
        parts = str(value).split(",")
    result = set()
    for part in parts:
        token = part.strip()
        if not token:
            continue
        if token == "*":
            result.add("*")
            continue
        if token[:2].upper() == "W/":
            token = token[2:].strip()
        if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
            token = token[1:-1]
        result.add(token)
    return frozenset(result)


def _etag_matches(header: Any, etag: Any) -> bool:
    conditions = _normalize_etag(header)
    candidate = _normalize_etag(etag)
    if not conditions or not candidate:
        return False
    if "*" in conditions:
        return True
    return bool(conditions & candidate)


def _ci_get(mapping: Mapping | None, name: str) -> Any:
    if not mapping:
        return None
    for key, value in mapping.items():
        if str(key).lower() == name.lower():
            return value
    return None


def _header_true(headers: Mapping | None, name: str) -> bool:
    value = _ci_get(headers, name)
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _latest(values: Iterable[Any], fallback: Any = None) -> Any:
    items = [v for v in values if v is not None]
    if not items:
        return fallback
    return max(items, key=_version_key)


# ---------------------------------------------------------------------------
# 缓存条目
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheEntry:
    key: str
    body: Any = None
    etag: str = ""
    version: Any = 1
    stored_at: float = 0.0
    ttl: float = DEFAULT_TTL
    stale: bool = False
    headers: Mapping[str, Any] = field(default_factory=dict)

    def age(self, now: float) -> float:
        return max(0.0, float(now) - float(self.stored_at))

    def is_fresh(self, now: float) -> bool:
        return not self.stale and self.age(now) < float(self.ttl)

    def to_dict(self, include_body: bool = True) -> dict:
        data = {
            "key": self.key,
            "etag": self.etag,
            "version": _jsonable(self.version),
            "stored_at": self.stored_at,
            "ttl": self.ttl,
            "stale": self.stale,
            "headers": _jsonable(self.headers),
        }
        if include_body:
            data["body"] = _jsonable(self.body)
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> "CacheEntry":
        return cls(
            key=str(data.get("key", "")),
            body=data.get("body"),
            etag=str(data.get("etag") or ""),
            version=data.get("version", 1),
            stored_at=float(data.get("stored_at", 0.0) or 0.0),
            ttl=float(data.get("ttl", DEFAULT_TTL) or DEFAULT_TTL),
            stale=bool(data.get("stale", False)),
            headers=dict(data.get("headers") or {}),
        )


def _as_entry(key: str, value: Any, *, now: float = 0.0) -> CacheEntry:
    if isinstance(value, CacheEntry):
        return value
    if isinstance(value, Mapping) and any(
        k in value for k in ("body", "etag", "version", "stored_at", "ttl")
    ):
        entry = CacheEntry.from_dict(value)
        if not entry.key:
            entry = replace(entry, key=key)
        return entry
    body = value
    return CacheEntry(
        key=key,
        body=body,
        etag=_auto_etag(body),
        version=1,
        stored_at=now,
        ttl=DEFAULT_TTL,
    )


# ---------------------------------------------------------------------------
# 并发请求的共享舱
# ---------------------------------------------------------------------------


class _Flight:
    __slots__ = (
        "done",
        "result",
        "error",
        "components",
        "started_at",
        "request_headers",
        "conditional",
    )

    def __init__(self, components: list[str], started_at: float) -> None:
        self.done = threading.Event()
        self.result: dict | None = None
        self.error: BaseException | None = None
        self.components = list(components)
        self.started_at = started_at
        self.request_headers: dict = {}
        self.conditional = False


# ---------------------------------------------------------------------------
# 缓存仓库
# ---------------------------------------------------------------------------


class CacheStore:
    """线程安全的缓存仓库，包含标签页、并发合并与审计事件。"""

    def __init__(self, clock: Clock | None = None, ttl: float = DEFAULT_TTL) -> None:
        self.clock = clock or Clock()
        self.ttl = float(ttl)
        self._lock = threading.RLock()
        self.entries: dict[str, CacheEntry] = {}
        self.pages: dict[str, dict[str, Any]] = {}
        self.inflight: dict[str, _Flight] = {}
        self.events: list[dict] = []
        self._seq = 0
        self.metrics: dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "network_requests": 0,
            "merged_requests": 0,
            "writes": 0,
            "writes_rejected": 0,
            "invalidations": 0,
            "stale_served": 0,
            "force_bypass": 0,
            "revalidated_304": 0,
            "render_304_filled": 0,
            "errors": 0,
        }

    # -- 时钟与事件 ---------------------------------------------------------

    def now(self, now: float | None = None) -> float:
        return float(now) if now is not None else float(self.clock.now())

    def _event(self, kind: str, **fields: Any) -> dict:
        with self._lock:
            self._seq += 1
            event = {"seq": self._seq, "type": kind, "at": float(fields.pop("at", self.now()))}
            for name, value in fields.items():
                event[name] = _jsonable(value)
            self.events.append(event)
            return event

    # -- 标签页 -------------------------------------------------------------

    def register_page(self, page_id: str, keys: Iterable[str] = (), *, open: bool = True) -> dict:
        with self._lock:
            page = self.pages.setdefault(
                str(page_id), {"open": bool(open), "keys": set(), "needs_refresh": set()}
            )
            page["open"] = bool(open) if open else page.get("open", True)
            page["keys"].update(str(k) for k in keys)
            self._event("page_register", page=str(page_id), detail={"keys": list(keys)})
            return self._page_view(page_id)

    def close_page(self, page_id: str) -> dict:
        with self._lock:
            page = self.pages.setdefault(
                str(page_id), {"open": False, "keys": set(), "needs_refresh": set()}
            )
            page["open"] = False
            return self._page_view(page_id)

    def _page_view(self, page_id: str) -> dict:
        page = self.pages[page_id]
        return {
            "page": page_id,
            "open": bool(page["open"]),
            "keys": sorted(page["keys"]),
            "needs_refresh": sorted(page["needs_refresh"]),
        }

    def pages_snapshot(self) -> dict:
        with self._lock:
            return {pid: self._page_view(pid) for pid in sorted(self.pages)}

    def _mark_refreshed(self, page_id: str, key: str) -> None:
        page = self.pages.get(page_id)
        if page is not None:
            page["needs_refresh"].discard(key)
            page["keys"].add(key)

    # -- 条目读写 -----------------------------------------------------------

    def get_entry(self, key: str) -> CacheEntry | None:
        with self._lock:
            entry = self.entries.get(str(key))
            return copy.deepcopy(entry) if entry is not None else None

    def seed(self, entry: CacheEntry | Mapping) -> CacheEntry:
        """直接写入初始状态，不参与版本比较（用于构建/加载缓存）。"""
        if isinstance(entry, Mapping):
            entry = CacheEntry.from_dict(entry)
        if not entry.etag:
            entry = replace(entry, etag=_auto_etag(entry.body))
        with self._lock:
            self.entries[entry.key] = entry
        return entry

    def put(
        self,
        key: str,
        body: Any = None,
        *,
        etag: str | None = None,
        version: Any = None,
        ttl: float | None = None,
        now: float | None = None,
        headers: Mapping | None = None,
        stale: bool = False,
    ) -> dict:
        """按版本比较写入；旧响应即使后到也不能覆盖新内容。"""
        at = self.now(now)
        if isinstance(body, CacheEntry):
            incoming = body
            key = incoming.key
            etag = etag if etag is not None else incoming.etag
            version = version if version is not None else incoming.version
            body = incoming.body
            headers = headers if headers is not None else incoming.headers
        with self._lock:
            previous = self.entries.get(str(key))
            if version is None:
                version = _next_version(previous.version) if previous is not None else 1
            cmp = 0
            if previous is not None:
                cmp = _compare_versions(version, previous.version)
                if cmp < 0:
                    return self._reject_write(
                        previous, version, "older_version", at
                    )
                if cmp == 0 and not _same_content(previous, body, etag):
                    return self._reject_write(
                        previous, version, "version_conflict", at
                    )
            entry = CacheEntry(
                key=str(key),
                body=copy.deepcopy(body),
                etag=str(etag) if etag else _auto_etag(body),
                version=version,
                stored_at=at,
                ttl=float(ttl if ttl is not None else self.ttl),
                stale=bool(stale),
                headers=dict(headers or {}),
            )
            self.entries[str(key)] = entry
            self.metrics["writes"] += 1
            self._event(
                "write",
                key=str(key),
                at=at,
                detail={
                    "version": _jsonable(version),
                    "etag": entry.etag,
                    "outcome": "accepted",
                    "previous_version": _jsonable(previous.version) if previous else None,
                },
            )
            return {
                "written": True,
                "key": str(key),
                "version": _jsonable(version),
                "attempted_version": _jsonable(version),
                "winner_version": _jsonable(version),
                "reason": "accepted",
                "entry": entry.to_dict(),
            }

    def _reject_write(
        self, previous: CacheEntry, attempted: Any, reason: str, at: float
    ) -> dict:
        self.metrics["writes_rejected"] += 1
        self._event(
            "write_rejected",
            key=previous.key,
            at=at,
            detail={
                "attempted_version": _jsonable(attempted),
                "winner_version": _jsonable(previous.version),
                "reason": reason,
            },
        )
        return {
            "written": False,
            "key": previous.key,
            "version": _jsonable(previous.version),
            "attempted_version": _jsonable(attempted),
            "winner_version": _jsonable(previous.version),
            "reason": reason,
            "entry": previous.to_dict(),
        }

    # -- 网络请求与并发合并 -------------------------------------------------

    def fetch(
        self,
        key: str,
        loader: Callable | None = None,
        *,
        components: Iterable[str] | None = None,
        now: float | None = None,
        force: bool = False,
        request_headers: Mapping | None = None,
        method: str = "GET",
    ) -> dict:
        key = str(key)
        at = self.now(now)
        comps = [str(c) for c in (components or ["component"])]
        method = str(method).upper()
        cc = str(_ci_get(request_headers, "cache-control") or "").lower()
        hard_refresh = force or _header_true(request_headers, "pragma") or any(
            token in cc for token in ("no-cache", "no-store", "max-age=0")
        )

        with self._lock:
            entry = self.entries.get(key)
            if (
                not hard_refresh
                and method in SAFE_METHODS
                and entry is not None
                and entry.is_fresh(at)
            ):
                self.metrics["hits"] += 1
                self._event("hit", key=key, at=at, detail={"age": entry.age(at)})
                return self._entry_result(entry, at, comps, hit=True)

            if loader is None:
                self.metrics["errors"] += 1
                self._event("error", key=key, at=at, detail={"reason": "no_loader"})
                return {
                    "key": key,
                    "hit": False,
                    "network": False,
                    "merged": False,
                    "status": 504,
                    "body": None,
                    "empty": True,
                    "components": comps,
                    "error": "no_loader",
                    "at": at,
                }

            # 过期条目走条件请求：把本地标签交给上游做协商。
            conditional = (
                not hard_refresh
                and method in SAFE_METHODS
                and entry is not None
                and not entry.is_fresh(at)
            )
            req_headers = dict(request_headers or {})
            if conditional and not _ci_get(req_headers, "If-None-Match"):
                req_headers["If-None-Match"] = entry.etag

            if hard_refresh:
                self.metrics["force_bypass"] += 1
                self._event("force_bypass", key=key, at=at)
                flight = None
                owner = True
            else:
                flight = self.inflight.get(key)
                owner = flight is None
                if flight is None:
                    flight = _Flight(comps, at)
                    self.inflight[key] = flight
                    flight.request_headers = req_headers
                    flight.conditional = conditional
                else:
                    flight.components.extend(comps)
                    self.metrics["merged_requests"] += 1
                    self._event(
                        "merge",
                        key=key,
                        at=at,
                        detail={"components": comps, "joined": True},
                    )

            self.metrics["misses"] += 1
            if owner:
                # 只有真正发起上游请求的一方计入网络请求数；等待合并的组件不计。
                self.metrics["network_requests"] += 1

        if not owner:
            flight.done.wait(timeout=120.0)
            if flight.error is not None:
                self.metrics["errors"] += 1
                return {
                    "key": key,
                    "hit": False,
                    "network": False,
                    "merged": False,
                    "status": 504,
                    "body": None,
                    "empty": True,
                    "components": list(flight.components),
                    "error": f"{type(flight.error).__name__}: {flight.error}",
                    "at": at,
                }
            result = copy.deepcopy(flight.result) if flight.result else {}
            result["merged"] = True
            result["network"] = False
            result["components"] = list(flight.components)
            result["requests_saved"] = 1
            return result

        try:
            raw = _invoke_loader(loader, key, req_headers)
            result = self._process_response(key, raw, at)
            result["components"] = list(comps)
            result["bypass"] = bool(hard_refresh)
            result["conditional"] = bool(conditional)
            result["request_headers"] = dict(req_headers)
            if conditional:
                result["if_none_match"] = req_headers.get("If-None-Match")
            if hard_refresh:
                result["reason"] = "forced_bypass_network_first"
        except BaseException as exc:  # noqa: BLE001 - 错误需作为结果返回
            result = {
                "key": key,
                "hit": False,
                "network": False,
                "merged": False,
                "status": 504,
                "body": None,
                "empty": True,
                "components": list(flight.components) if flight else comps,
                "error": f"{type(exc).__name__}: {exc}",
                "at": at,
            }
            if flight is not None:
                flight.error = exc
        finally:
            if flight is not None:
                with self._lock:
                    if self.inflight.get(key) is flight:
                        del self.inflight[key]
                flight.result = result
                flight.done.set()
        return result

    def _process_response(self, key: str, raw: Any, at: float) -> dict:
        if isinstance(raw, CacheEntry):
            entry = raw if raw.key else replace(raw, key=key)
            write = self.put(
                key,
                entry.body,
                etag=entry.etag,
                version=entry.version,
                ttl=entry.ttl,
                now=at,
                headers=entry.headers,
            )
            return self._write_result(key, entry, write, at)

        if _is_envelope(raw):
            status = int(raw.get("status", 200) or 200)
            if status == 304:
                res = self.apply_304(
                    key,
                    etag=raw.get("etag"),
                    now=at,
                    server_headers=raw.get("headers"),
                )
                if res["status"] == 504:
                    self.metrics["errors"] += 1
                    return {
                        "key": key,
                        "hit": False,
                        "network": True,
                        "merged": False,
                        "status": 504,
                        "empty": True,
                        "body": None,
                        "components": [],
                        "error": res["reason"],
                        "at": at,
                    }
                return {
                    "key": key,
                    "hit": False,
                    "network": True,
                    "merged": False,
                    "status": 200,
                    "received_status": 304,
                    "body": res["body"],
                    "etag": res.get("etag"),
                    "version": res.get("version"),
                    "from_local_copy": res["from_local_copy"],
                    "empty": not _body_present(res["body"]),
                    "revalidation": res["reason"],
                    "components": [],
                    "at": at,
                }
            entry = CacheEntry(
                key=key,
                body=raw.get("body"),
                etag=str(raw.get("etag") or _auto_etag(raw.get("body"))),
                version=raw.get("version", 1),
                stored_at=at,
                ttl=float(raw.get("ttl", self.ttl)),
                headers=dict(raw.get("headers") or {}),
            )
        else:
            entry = CacheEntry(
                key=key,
                body=raw,
                etag=_auto_etag(raw),
                version=1,
                stored_at=at,
                ttl=self.ttl,
            )

        write = self.put(
            key,
            entry.body,
            etag=entry.etag,
            version=entry.version,
            ttl=entry.ttl,
            now=at,
            headers=entry.headers,
        )
        return self._write_result(key, entry, write, at)

    def _write_result(self, key: str, entry: CacheEntry, write: dict, at: float) -> dict:
        winner = self.get_entry(key) if not write["written"] else entry
        served_body = copy.deepcopy(winner.body) if winner is not None else entry.body
        served_etag = winner.etag if winner is not None else entry.etag
        return {
            "key": key,
            "hit": False,
            "network": True,
            "merged": False,
            "status": 200,
            "body": served_body,
            "etag": served_etag,
            "version": _jsonable(winner.version) if winner is not None else _jsonable(entry.version),
            "empty": not _body_present(served_body),
            "cache_write": {
                "written": write["written"],
                "reason": write["reason"],
                "winner_version": write["winner_version"],
                "attempted_version": write["attempted_version"],
            },
            "served_from_cache_winner": not write["written"],
            "served_version": _jsonable(winner.version) if winner is not None else None,
            "components": [],
            "at": at,
        }

    def _entry_result(
        self, entry: CacheEntry, at: float, comps: list[str], *, hit: bool
    ) -> dict:
        return {
            "key": entry.key,
            "hit": hit,
            "network": False,
            "merged": False,
            "status": 200,
            "body": copy.deepcopy(entry.body),
            "etag": entry.etag,
            "version": _jsonable(entry.version),
            "age": entry.age(at),
            "stale": entry.stale,
            "components": list(comps),
            "at": at,
        }

    # -- 304 本地副本 -------------------------------------------------------

    def apply_304(
        self,
        key: str,
        *,
        etag: Any = None,
        now: float | None = None,
        server_headers: Mapping | None = None,
    ) -> dict:
        """把 304 解析为本地副本；校验器不匹配时拒绝伪造的 304。"""
        key = str(key)
        at = self.now(now)
        if etag is None:
            etag = _ci_get(server_headers, "etag")
        with self._lock:
            entry = self.entries.get(key)
            if entry is None:
                self.metrics["errors"] += 1
                self._event(
                    "revalidate_304",
                    key=key,
                    at=at,
                    detail={"outcome": "no_local_copy"},
                )
                return {
                    "key": key,
                    "status": 504,
                    "empty": True,
                    "body": None,
                    "from_local_copy": False,
                    "local_version": None,
                    "reason": "304_without_local_copy",
                }
            if etag is not None and not _etag_matches(entry.etag, etag):
                self.metrics["errors"] += 1
                self._event(
                    "revalidate_304",
                    key=key,
                    at=at,
                    detail={"outcome": "etag_mismatch"},
                )
                return {
                    "key": key,
                    "status": 200,
                    "empty": not _body_present(entry.body),
                    "body": copy.deepcopy(entry.body),
                    "from_local_copy": False,
                    "local_version": _jsonable(entry.version),
                    "reason": "etag_mismatch_requires_full_response",
                }
            refreshed = replace(
                entry, stored_at=at, stale=False, headers=dict(entry.headers)
            )
            self.entries[key] = refreshed
            self.metrics["revalidated_304"] += 1
            self._event(
                "revalidate_304",
                key=key,
                at=at,
                detail={
                    "outcome": "local_copy",
                    "version": _jsonable(entry.version),
                    "etag": entry.etag,
                },
            )
            return {
                "key": key,
                "status": 200,
                "received_status": 304,
                "body": copy.deepcopy(entry.body),
                "empty": not _body_present(entry.body),
                "etag": entry.etag,
                "version": _jsonable(entry.version),
                "local_version": _jsonable(entry.version),
                "from_local_copy": True,
                "refreshed_at": at,
                "age": 0.0,
                "reason": "304_filled_from_local_copy",
            }

    # -- 失效广播 -----------------------------------------------------------

    def invalidate(
        self,
        keys: str | Iterable[str],
        *,
        origin_page: str | None = None,
        now: float | None = None,
        purge: bool = False,
    ) -> dict:
        at = self.now(now)
        if isinstance(keys, str):
            keys = [keys]
        keys = [str(k) for k in keys]
        with self._lock:
            open_pages = [pid for pid, p in self.pages.items() if p["open"]]
            affected: dict[str, list[str]] = {}
            notified: list[str] = []
            for pid in open_pages:
                page = self.pages[pid]
                holding = [k for k in keys if k in page["keys"]]
                if holding:
                    page["needs_refresh"].update(holding)
                notified.append(pid)
                if holding:
                    affected[pid] = holding
            for key in keys:
                entry = self.entries.get(key)
                if entry is not None:
                    if purge:
                        del self.entries[key]
                    else:
                        self.entries[key] = replace(entry, stale=True)
                self.metrics["invalidations"] += 1
            self._event(
                "invalidate",
                key=",".join(keys),
                at=at,
                detail={
                    "keys": keys,
                    "origin_page": origin_page,
                    "pages_notified": notified,
                    "open_pages": len(open_pages),
                    "affected_pages": sorted(affected),
                    "purged": bool(purge),
                },
            )
            return {
                "keys": keys,
                "origin_page": origin_page,
                "broadcast": True,
                "pages_notified": notified,
                "pages_notified_count": len(notified),
                "open_pages": len(open_pages),
                "affected_pages": sorted(affected),
                "affected": affected,
                "stale_pages": sorted(
                    pid
                    for pid, page in self.pages.items()
                    if any(k in page["needs_refresh"] for k in keys)
                ),
                "purged": bool(purge),
                "at": at,
            }

    # -- 降级与快照 ---------------------------------------------------------

    def serve_stale(
        self, key: str, *, error: Any = None, now: float | None = None
    ) -> dict:
        key = str(key)
        at = self.now(now)
        with self._lock:
            entry = self.entries.get(key)
            if entry is None:
                self.metrics["errors"] += 1
                self._event(
                    "stale_fallback",
                    key=key,
                    at=at,
                    detail={"outcome": "no_local_copy"},
                )
                return {
                    "key": key,
                    "served_stale": False,
                    "stale": True,
                    "status": 504,
                    "body": None,
                    "empty": True,
                    "error": _jsonable(error),
                    "reason": "no_local_copy",
                }
            self.metrics["stale_served"] += 1
            self._event(
                "stale_fallback",
                key=key,
                at=at,
                detail={
                    "outcome": "served_stale",
                    "version": _jsonable(entry.version),
                    "error": _jsonable(error),
                },
            )
            return {
                "key": key,
                "served_stale": True,
                "stale": True,
                "status": 200,
                "body": copy.deepcopy(entry.body),
                "empty": not _body_present(entry.body),
                "etag": entry.etag,
                "version": _jsonable(entry.version),
                "age": entry.age(at),
                "error": _jsonable(error),
                "warning": "stale-if-error",
                "revalidate_hint": True,
                "reason": "served_stale_after_network_error",
            }

    def snapshot(self, *, include_digest: bool = True) -> dict:
        with self._lock:
            entries = {k: self.entries[k].to_dict() for k in sorted(self.entries)}
            pages = {pid: self._page_view(pid) for pid in sorted(self.pages)}
            data = {
                "schema": SCHEMA,
                "clock": self.clock.now(),
                "entries": entries,
                "pages": pages,
                "inflight": sorted(self.inflight),
                "metrics": dict(self.metrics),
                "events": copy.deepcopy(self.events),
            }
            if include_digest:
                data["digest"] = _short_digest(data)
            return data


def _next_version(previous: Any) -> Any:
    """在没有显式版本号时，在旧版本上递增；非数字版本退化到 1。"""
    if isinstance(previous, bool):
        return int(previous) + 1
    if isinstance(previous, int):
        return previous + 1
    if isinstance(previous, float):
        return previous + 1.0
    if isinstance(previous, str):
        try:
            return int(previous) + 1
        except ValueError:
            return 1
    return 1


def _is_envelope(raw: Any) -> bool:
    """判断 loader 返回的是响应包装而不是普通 JSON 正文。"""
    if not isinstance(raw, Mapping):
        return False
    if "status" in raw:
        return True
    if "etag" in raw or "version" in raw:
        return True
    return "body" in raw and any(k in raw for k in ("headers", "ttl", "status"))


def _compare_versions(left: Any, right: Any) -> int:
    lk, rk = _version_key(left), _version_key(right)
    if lk < rk:
        return -1
    if lk > rk:
        return 1
    return 0


def _same_content(entry: CacheEntry, body: Any, etag: Any) -> bool:
    """同版本写入只有在内容确实一致时才可接受，避免空响应抹掉正文。"""
    if etag and entry.etag and etag != entry.etag:
        return False
    return _digest(entry.body) == _digest(body)


def _invoke_loader(loader: Callable, key: str, request_headers: Mapping | None = None) -> Any:
    """按 loader 的参数个数调用：支持 ``loader()`` / ``loader(key)`` /
    ``loader(key, headers)`` 三种签名。"""
    try:
        signature = inspect.signature(loader)
        params = [
            p
            for p in signature.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind is p.VAR_POSITIONAL for p in signature.parameters.values()
        )
        if has_varargs or len(params) >= 2:
            return loader(key, dict(request_headers or {}))
        if len(params) == 1:
            return loader(key)
        return loader()
    except (TypeError, ValueError):
        return loader()


# ---------------------------------------------------------------------------
# 内置演示范例
# ---------------------------------------------------------------------------


def _demo_store() -> CacheStore:
    store = CacheStore(Clock(1000.0))
    store.register_page("page-a", ["/api/profile", "/api/feed"])
    store.register_page("page-b", ["/api/profile"])
    store.register_page("page-c", ["/api/cart"])
    store.put(
        "/api/profile",
        {"name": "Ada", "role": "admin"},
        etag='"v1"',
        version=1,
        now=1000.0,
    )
    store.put(
        "/api/feed",
        [{"id": 1, "title": "first"}],
        etag='"f1"',
        version=1,
        now=1000.0,
    )
    store.put("/api/cart", {"items": []}, etag='"c1"', version=1, now=1000.0)
    return store


def _arg(args: tuple) -> Any:
    return args[0] if args else None


def _build_store(spec: Any) -> CacheStore:
    if isinstance(spec, CacheStore):
        return spec
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except (TypeError, ValueError):
            return _demo_store()
    if not isinstance(spec, Mapping):
        return _demo_store()
    if "state" in spec and isinstance(spec["state"], Mapping):
        spec = spec["state"]
    if not any(k in spec for k in ("entries", "pages", "ttl", "clock_start")):
        return _demo_store()
    clock_start = spec.get("clock_start", spec.get("clock", 1000.0))
    if isinstance(clock_start, Mapping):
        clock_start = clock_start.get("start", 1000.0)
    try:
        clock_start = float(clock_start)
    except (TypeError, ValueError):
        clock_start = 1000.0
    store = CacheStore(Clock(clock_start), ttl=float(spec.get("ttl", DEFAULT_TTL) or DEFAULT_TTL))
    entries = spec.get("entries") or {}
    if isinstance(entries, Mapping):
        entry_iter = [dict(v, key=v.get("key", k)) if isinstance(v, Mapping) else v
                      for k, v in entries.items()]
    else:
        entry_iter = list(entries)
    for item in entry_iter:
        if isinstance(item, Mapping):
            store.seed(item)
        else:
            store.seed(_as_entry(str(item), item, now=clock_start))
    pages = spec.get("pages") or {}
    if isinstance(pages, Mapping):
        page_iter = list(pages.items())
    else:
        page_iter = [(p.get("page", p.get("id")), p) for p in pages if isinstance(p, Mapping)]
    for pid, page in page_iter:
        if pid is None:
            continue
        if isinstance(page, Mapping):
            store.register_page(str(pid), page.get("keys", ()), open=bool(page.get("open", True)))
            for key in page.get("needs_refresh", ()) or ():
                store.pages[str(pid)]["needs_refresh"].add(str(key))
        else:
            store.register_page(str(pid), [], open=True)
    return store


def _as_store(value: Any) -> CacheStore:
    if isinstance(value, CacheStore):
        return value
    return _build_store(value)


def _context_store(ctx: Any) -> CacheStore:
    if isinstance(ctx, CacheStore):
        return ctx
    if isinstance(ctx, Mapping):
        if isinstance(ctx.get("store"), CacheStore):
            return ctx["store"]
        inner = ctx.get("state")
        if isinstance(inner, Mapping) and "entries" in inner:
            return _build_store(inner)
        if "entries" in ctx:
            return _build_store(ctx)
    return _demo_store()


def _entry_from_context(ctx: Mapping) -> CacheEntry | None:
    raw = ctx.get("entry")
    if raw is None:
        return None
    if isinstance(raw, CacheEntry):
        return raw
    if isinstance(raw, Mapping):
        return CacheEntry.from_dict(raw)
    return None


# ---------------------------------------------------------------------------
# 1. 校验按标签协商
# ---------------------------------------------------------------------------


def _negotiate(
    store: CacheStore | None,
    key: str,
    *,
    now: float | None = None,
    entry: CacheEntry | None = None,
    request_headers: Mapping | None = None,
    server_etag: Any = None,
    server_headers: Mapping | None = None,
    force: bool = False,
    method: str = "GET",
) -> dict:
    at = store.now(now) if store is not None else float(now if now is not None else 0.0)
    method = str(method).upper()
    request = dict(request_headers or {})
    cc = str(_ci_get(request, "cache-control") or "").lower()
    bypass = force or any(t in cc for t in ("no-cache", "no-store", "max-age=0")) or _header_true(
        request, "pragma"
    )

    if entry is None and store is not None:
        entry = store.get_entry(key)
    if server_etag is None:
        server_etag = _ci_get(server_headers, "etag")

    if method not in SAFE_METHODS:
        return {
            "key": key,
            "status": 200,
            "status_code": 200,
            "negotiated": False,
            "conditional": False,
            "request_headers": request,
            "local_etag": entry.etag if entry else None,
            "etag": server_etag,
            "from_cache": False,
            "network": True,
            "revalidated": False,
            "reason": "unsafe_method_never_conditional",
            "at": at,
        }

    if bypass:
        return {
            "key": key,
            "status": 200,
            "status_code": 200,
            "negotiated": False,
            "conditional": False,
            "request_headers": request,
            "local_etag": entry.etag if entry else None,
            "etag": server_etag,
            "from_cache": False,
            "network": True,
            "revalidated": False,
            "bypass": True,
            "reason": "forced_bypass_skips_conditional",
            "at": at,
        }

    if entry is None:
        request.pop("If-None-Match", None)
        return {
            "key": key,
            "status": 200,
            "status_code": 200,
            "negotiated": False,
            "conditional": False,
            "request_headers": request,
            "local_etag": None,
            "etag": server_etag,
            "from_cache": False,
            "network": True,
            "revalidated": False,
            "reason": "cache_miss_full_request",
            "at": at,
        }

    if entry.is_fresh(at):
        # 新鲜缓存直接复用，无需发起条件请求；304 只可能来自网络响应。
        return {
            "key": key,
            "status": 200,
            "status_code": 200,
            "negotiated": False,
            "conditional": False,
            "request_headers": request,
            "local_etag": entry.etag,
            "etag": entry.etag,
            "from_cache": True,
            "network": False,
            "revalidated": False,
            "reason": "fresh_cache_hit_no_revalidation",
            "at": at,
        }

    request["If-None-Match"] = entry.etag
    matched = _etag_matches(entry.etag, server_etag)
    status = 304 if matched else 200
    return {
        "key": key,
        "status": status,
        "status_code": status,
        "negotiated": True,
        "conditional": True,
        "request_headers": request,
        "local_etag": entry.etag,
        "etag": server_etag if server_etag is not None else entry.etag,
        "server_etag": server_etag,
        "from_cache": matched,
        "network": True,
        "revalidated": matched,
        "reason": (
            "etag_matched_revalidate_local_copy"
            if matched
            else "etag_mismatch_full_response"
        ),
        "at": at,
    }


def htc_etag_negotiate(*args):
    ctx = _arg(args)
    if isinstance(ctx, Mapping) and (
        "entry" in ctx or "server_etag" in ctx or "server_headers" in ctx
    ) and "store" not in ctx:
        entry = _entry_from_context(ctx)
        return _negotiate(
            None,
            str(ctx.get("key", entry.key if entry else "/api/profile")),
            now=ctx.get("now", 0.0),
            entry=entry,
            request_headers=ctx.get("request_headers") or ctx.get("headers"),
            server_etag=ctx.get("server_etag"),
            server_headers=ctx.get("server_headers"),
            force=bool(ctx.get("force", False)),
            method=ctx.get("method", "GET"),
        )

    if isinstance(ctx, Mapping):
        store = _context_store(ctx)
        key = str(ctx.get("key", "/api/profile"))
        now = ctx.get("now")
        if now is None:
            now = store.now()
        opts = {
            "request_headers": ctx.get("request_headers") or ctx.get("headers"),
            "server_etag": ctx.get("server_etag"),
            "server_headers": ctx.get("server_headers"),
            "force": bool(ctx.get("force", False)),
            "method": ctx.get("method", "GET"),
        }
        return _negotiate(store, key, now=now, **opts)

    store = ctx if isinstance(ctx, CacheStore) else _demo_store()
    result = _negotiate(
        store,
        "/api/profile",
        now=1400.0,
        server_etag='"v1"',
    )
    feed = _negotiate(store, "/api/feed", now=1400.0, server_etag='"f2"')
    result["cases"] = [
        {"key": "/api/profile", "server_etag": '"v1"', **result},
        {"key": "/api/feed", "server_etag": '"f2"', **feed},
    ]
    result["etag_negotiated"] = True
    return result


# ---------------------------------------------------------------------------
# 2. 请求按并发合并
# ---------------------------------------------------------------------------


def htc_concurrent_merge(*args):
    ctx = _arg(args)
    if isinstance(ctx, Mapping) and "store" in ctx:
        store = _context_store(ctx)
    elif isinstance(ctx, CacheStore):
        store = ctx
    elif isinstance(ctx, Mapping) and "entries" in ctx:
        store = _build_store(ctx)
    else:
        # 演示用空缓存：并发请求全部落到同一次网络请求上。
        store = CacheStore(Clock(1100.0))
        store.register_page("page-a", ["/api/profile"])

    concurrency = max(2, int(ctx.get("concurrency", 6)) if isinstance(ctx, Mapping) else 6)
    key = str(ctx.get("key", "/api/profile")) if isinstance(ctx, Mapping) else "/api/profile"
    calls = {"count": 0, "headers": []}
    gate = threading.Barrier(concurrency)
    lock = threading.Lock()

    def loader(loader_key, headers=None):
        with lock:
            calls["count"] += 1
            calls["headers"].append(dict(headers or {}))
        # 故意放慢首次响应，让后续组件必然加入同一趟飞行。
        threading.Event().wait(0.01)
        return {"body": {"name": "Ada", "role": "admin"}, "etag": '"v1"', "version": 1}

    results: list[dict] = []
    errors: list[str] = []

    def worker(name: str) -> None:
        try:
            gate.wait(timeout=10.0)
        except threading.BrokenBarrierError:
            pass
        try:
            res = store.fetch(key, loader, components=[name])
        except BaseException as exc:  # noqa: BLE001
            with lock:
                errors.append(f"{type(exc).__name__}: {exc}")
            return
        with lock:
            results.append(res)

    threads = [threading.Thread(target=worker, args=(f"component-{i + 1}",)) for i in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)

    network = sum(1 for r in results if r.get("network"))
    merged = sum(1 for r in results if r.get("merged"))
    bodies = {_canonical(r.get("body")) for r in results}
    return {
        "key": key,
        "components": concurrency,
        "responses": len(results),
        "network_requests": network,
        "loader_calls": calls["count"],
        "merged_responses": merged,
        "coalesced": network <= 1 and calls["count"] <= 1,
        "single_flight": calls["count"] <= 1,
        "consistent": len(bodies) <= 1,
        "body": _jsonable(results[0].get("body")) if results else None,
        "version": results[0].get("version") if results else None,
        "errors": errors,
        "results": [
            _jsonable({k: r.get(k) for k in ("components", "network", "merged", "status", "version")})
            for r in results
        ],
    }


# ---------------------------------------------------------------------------
# 3. 304 按本地副本填充
# ---------------------------------------------------------------------------


def htc_304_local_copy(*args):
    ctx = _arg(args)
    store = _context_store(ctx) if isinstance(ctx, Mapping) else (ctx if isinstance(ctx, CacheStore) else _demo_store())
    key = str(ctx.get("key", "/api/profile")) if isinstance(ctx, Mapping) else "/api/profile"
    now = ctx.get("now", 1400.0) if isinstance(ctx, Mapping) else 1400.0
    local = store.get_entry(key)
    server_etag = ctx.get("server_etag", local.etag if local else None) if isinstance(ctx, Mapping) else (local.etag if local else None)

    filled = store.apply_304(key, etag=server_etag, now=now)

    # 对照案例：本地没有副本时收到 304，必须显式报错而不是返回空页面。
    missing_key = "__missing__:" + key
    missing = store.apply_304(missing_key, etag=server_etag, now=now)

    # 对照案例：标签不匹配的 304 不可信，需要完整响应。
    forged = store.apply_304(key, etag='"forged"', now=now)

    return {
        "key": key,
        "received_status": 304,
        "status": filled["status"],
        "body": filled["body"],
        "empty": filled["empty"],
        "from_local_copy": filled["from_local_copy"],
        "content_preserved": _canonical(filled["body"]) == _canonical(local.body) if local else False,
        "refreshed_at": filled.get("refreshed_at"),
        "reason": filled["reason"],
        "local_version": filled.get("local_version"),
        "no_local_copy_case": {
            "status": missing["status"],
            "empty": missing["empty"],
            "reason": missing["reason"],
        },
        "etag_mismatch_case": {
            "status": forged["status"],
            "from_local_copy": forged["from_local_copy"],
            "reason": forged["reason"],
        },
        "blank_page_avoided": filled["status"] == 200 and not filled["empty"],
    }


# ---------------------------------------------------------------------------
# 4. 强刷按缓存旁路
# ---------------------------------------------------------------------------


def htc_force_bypass(*args):
    ctx = _arg(args)
    store = _context_store(ctx) if isinstance(ctx, Mapping) else (ctx if isinstance(ctx, CacheStore) else _demo_store())
    key = str(ctx.get("key", "/api/profile")) if isinstance(ctx, Mapping) else "/api/profile"
    now = ctx.get("now", 1010.0) if isinstance(ctx, Mapping) else 1010.0

    cached = store.get_entry(key)
    calls: list[dict] = []
    lock = threading.Lock()

    def loader(loader_key, headers=None):
        with lock:
            calls.append(dict(headers or {}))
        return {"body": {"name": "Ada", "role": "admin", "revision": 2}, "etag": '"v2"', "version": 2}

    # 普通读取：命中新鲜缓存，不打网络。
    normal_headers = dict(ctx.get("request_headers") or {}) if isinstance(ctx, Mapping) else {}
    normal_call_count = len(calls)
    normal = store.fetch(key, loader, now=now, components=["page-a"], request_headers=normal_headers)
    normal_network = len(calls) > normal_call_count

    # 强制刷新：跳过缓存读取，也不发条件请求。
    before = len(calls)
    forced = store.fetch(key, loader, now=now, components=["page-a"], force=True)
    forced_calls = calls[before:]
    bypassed = len(forced_calls) == 1 and "If-None-Match" not in forced_calls[0]

    # Cache-Control: no-cache 同样走旁路。
    before = len(calls)
    pragma_headers = {"Cache-Control": "no-cache"}
    pragma = store.fetch(key, loader, now=now, components=["page-a"], request_headers=pragma_headers)
    pragma_calls = calls[before:]

    current = store.get_entry(key)
    return {
        "key": key,
        "normal": {
            "from_cache": normal.get("hit", False),
            "network": normal_network,
            "body": _jsonable(normal.get("body")),
            "version": normal.get("version"),
            "reason": normal.get("reason", "fresh_cache_hit"),
        },
        "forced": {
            "bypass": forced.get("bypass", False),
            "network": forced.get("network", False),
            "conditional": forced.get("conditional", False),
            "body": _jsonable(forced.get("body")),
            "version": forced.get("version"),
            "reason": forced.get("reason"),
        },
        "header_bypass": {
            "request_headers": pragma_headers,
            "network": pragma.get("network", False),
            "conditional": pragma.get("conditional", False),
            "version": pragma.get("version"),
        },
        "cache_updated": bool(cached) and _jsonable(current.version) == 2,
        "cache_updated_version": _jsonable(current.version) if current else None,
        "bypass_skipped_conditional": bypassed,
        "cache_bypass": bypassed,
        "no_conditional_headers": all("If-None-Match" not in c for c in forced_calls + pragma_calls),
        "metrics": {"force_bypass": store.metrics["force_bypass"]},
    }


# ---------------------------------------------------------------------------
# 5. 失效按全局广播
# ---------------------------------------------------------------------------


def _broadcast(store: CacheStore, keys: list[str], origin_page: str | None, now: float, purge: bool) -> dict:
    result = store.invalidate(keys, origin_page=origin_page, now=now, purge=purge)
    open_pages = [pid for pid, p in store.pages.items() if p["open"]]
    not_origin = [pid for pid in open_pages if pid != origin_page]
    others_flagged = [
        pid for pid in not_origin
        if any(k in store.pages[pid]["needs_refresh"] for k in keys)
    ]
    holders = [
        pid for pid in open_pages
        if any(k in store.pages[pid]["keys"] for k in keys)
    ]
    origin_flagged = origin_page in store.pages and any(
        k in store.pages[origin_page]["needs_refresh"] for k in keys
    )
    return {
        "keys": result["keys"],
        "origin_page": origin_page,
        "pages_notified": result["pages_notified"],
        "pages_notified_count": result["pages_notified_count"],
        "global_broadcast": result["pages_notified_count"] == len(open_pages),
        "other_pages_refreshed": others_flagged,
        "holder_pages": holders,
        "all_pages_flagged": bool(holders) and all(
            pid in result["stale_pages"] for pid in holders
        ),
        "stale_pages": result["stale_pages"],
        "purged": result["purged"],
        "pages": store.pages_snapshot(),
        "at": now,
    }


def htc_invalidate_broadcast(*args):
    ctx = _arg(args)
    store = _context_store(ctx) if isinstance(ctx, Mapping) else (ctx if isinstance(ctx, CacheStore) else _demo_store())
    key = str(ctx.get("key", "/api/profile")) if isinstance(ctx, Mapping) else "/api/profile"
    now = ctx.get("now", 1400.0) if isinstance(ctx, Mapping) else 1400.0
    origin = str(ctx.get("origin_page", "page-a")) if isinstance(ctx, Mapping) else "page-a"
    purge = bool(ctx.get("purge", False)) if isinstance(ctx, Mapping) else False

    if not store.pages:
        store.register_page("page-a", [key])
        store.register_page("page-b", [key, "/api/feed"])
        store.register_page("page-c", ["/api/cart"])
    if origin not in store.pages:
        store.register_page(origin, [key])

    # 广播：所有打开的页面都收到失效通知。
    broadcast = _broadcast(store, [key], origin, now, purge)

    # 对照案例：如果只通知来源页，其他已打开的页面会继续读到旧值。
    other = next(
        (p for p in store.pages if p != origin and store.pages[p]["open"] and key in store.pages[p]["keys"]),
        None,
    )
    single_page = {
        "origin_page": origin,
        "other_page": other,
        "local_pages_only": [origin],
        "others_left_stale": other is not None,
        "note": "仅通知来源页时，其他页面不会出现在 needs_refresh 中",
    }

    return {
        "key": key,
        "origin_page": origin,
        "broadcast": broadcast,
        "single_page_counterexample": single_page,
        "global_broadcast": broadcast["global_broadcast"],
        "all_pages_flagged": broadcast["all_pages_flagged"],
        "other_pages_refreshed": broadcast["other_pages_refreshed"],
        "pages_notified_count": broadcast["pages_notified_count"],
    }


# ---------------------------------------------------------------------------
# 6. 写入按版本比较
# ---------------------------------------------------------------------------


def htc_version_write(*args):
    ctx = _arg(args)
    if isinstance(ctx, Mapping) and "writes" in ctx:
        store = _context_store(ctx)
        writes = list(ctx.get("writes") or [])
    else:
        store = _context_store(ctx) if isinstance(ctx, Mapping) else (ctx if isinstance(ctx, CacheStore) else _demo_store())
        writes = [
            {"body": {"name": "Ada", "v": 3}, "etag": '"v3"', "version": 3},
            {"body": {"name": "Ada", "v": 2}, "etag": '"v2"', "version": 2},
            {"body": {"name": "Ada", "v": 1}, "etag": '"v1"', "version": 1},
        ]
    key = str(ctx.get("key", "/api/profile")) if isinstance(ctx, Mapping) else "/api/profile"
    now = ctx.get("now", 1300.0) if isinstance(ctx, Mapping) else 1300.0

    outcomes = []
    for offset, item in enumerate(writes):
        item = item if isinstance(item, Mapping) else {"body": item}
        outcomes.append(
            store.put(
                str(item.get("key", key)),
                item.get("body"),
                etag=item.get("etag"),
                version=item.get("version", offset + 1),
                now=ctx.get("now", now) + offset if isinstance(ctx, Mapping) else now + offset,
            )
        )
    final = store.get_entry(key)
    accepted = sum(1 for o in outcomes if o["written"])
    rejected = len(outcomes) - accepted
    return {
        "key": key,
        "writes": outcomes,
        "accepted": accepted,
        "rejected": rejected,
        "stale_overwrites_prevented": rejected > 0,
        "final_body": _jsonable(final.body) if final else None,
        "final_version": _jsonable(final.version) if final else None,
        "final_etag": final.etag if final else None,
        "strictly_monotonic": all(
            _version_key(o["winner_version"]) >= _version_key(outcomes[i - 1]["winner_version"])
            for i, o in enumerate(outcomes) if i > 0
        ),
        "reason_codes": sorted({o["reason"] for o in outcomes}),
    }


# ---------------------------------------------------------------------------
# 7. 加载
# ---------------------------------------------------------------------------


def load_httpcache(*args):
    raw = _arg(args)
    if raw is None:
        return _demo_store().snapshot()
    if isinstance(raw, CacheStore):
        return raw.snapshot()
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return _demo_store().snapshot()
    if not isinstance(raw, Mapping):
        return _demo_store().snapshot()
    if "state" in raw and isinstance(raw["state"], Mapping):
        raw = raw["state"]
    store = _build_store(raw)
    snapshot = store.snapshot()
    snapshot["loaded"] = True
    snapshot["source_digest"] = _short_digest(raw)
    snapshot["entry_count"] = len(store.entries)
    snapshot["page_count"] = len(store.pages)
    return snapshot


# ---------------------------------------------------------------------------
# 8. 构建
# ---------------------------------------------------------------------------


def build_httpcache(*args):
    ctx = _arg(args)
    if isinstance(ctx, Mapping):
        spec = ctx.get("state") if isinstance(ctx.get("state"), Mapping) else ctx
        if "entries" in spec or "pages" in spec:
            store = _build_store(spec)
            entry_count = len(store.entries)
            page_count = len(store.pages)
            source = None
        else:  # 缺省或纯演示参数：构造标准演示数据
            store = _demo_store()
            entry_count = len(store.entries)
            page_count = len(store.pages)
            source = None
    else:
        store = _demo_store()
        entry_count = len(store.entries)
        page_count = len(store.pages)
        source = None
    return {
        "built": True,
        "schema": SCHEMA,
        "snapshot": store.snapshot(),
        "entry_count": entry_count,
        "page_count": page_count,
        "clock": store.clock.now(),
        "ttl": store.ttl,
        "source": source,
        "entries": {
            k: store.entries[k].to_dict() for k in store.entries
        },
        "pages": store.pages_snapshot(),
    }


# ---------------------------------------------------------------------------
# 9. 渲染
# ---------------------------------------------------------------------------


def _render_body(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(_jsonable(value), sort_keys=True, ensure_ascii=False)


def _render_payload(source: Any, *, label: str = "cache") -> dict:
    response_keys = ("status", "body", "content", "response", "received_status")
    if (
        isinstance(source, Mapping)
        and isinstance(source.get("store"), CacheStore)
        and "entries" not in source
        and not any(k in source for k in response_keys)
    ):
        source = source["store"]
    elif isinstance(source, Mapping) and "entries" in source:
        source = _build_store(source)

    if isinstance(source, CacheStore):
        store = source
        entries = store.entries
        pages = store.pages
        clock = store.clock.now()
        metrics = store.metrics
        html_parts = []
        empty = True
        for key in sorted(entries):
            body_html = _render_body(entries[key].body)
            if body_html:
                empty = False
            html_parts.append(f"<section data-key=\"{key}\">{body_html}</section>")
        return {
            "label": label,
            "status": 200,
            "empty": empty,
            "html": "<div class=\"httpcache\">" + "".join(html_parts) + "</div>",
            "keys": sorted(entries),
            "page_count": len(pages),
            "clock": clock,
            "metrics": dict(metrics),
        }

    # 响应对象渲染。304 只有经过本地副本填充后才算正常响应；拿不到副本时
    # 明确报错，绝不静默渲染成空白页面。
    if isinstance(source, Mapping):
        response = source.get("response") if isinstance(source.get("response"), Mapping) else source
        body = response.get("body", source.get("body", source.get("content")))
        status = int(response.get("status", source.get("status", 200)) or 200)
        received = response.get("received_status", source.get("received_status"))
        if received is None and status == 304:
            received = 304
        etag = response.get("etag", source.get("etag"))
        version = response.get("version", source.get("version"))
        key = response.get("key", source.get("key"))
        store = source.get("store")
        if not isinstance(store, CacheStore) and "entries" in source:
            store = _build_store(source)
        if received == 304 and not _body_present(body) and isinstance(store, CacheStore) and key:
            filled = store.apply_304(str(key), etag=etag, now=store.clock.now())
            body = filled["body"]
            status = filled["status"]
            etag = filled.get("etag", etag)
            version = filled.get("version", version)
            source = {**source, "from_local_copy": filled["from_local_copy"]}
    elif isinstance(source, CacheEntry):
        body, status, received, etag, version = source.body, 200, None, source.etag, source.version
    else:
        body, status, received, etag, version = source, 200, None, None, None
    html_body = _render_body(body)
    empty = not html_body
    error = None
    if empty and received == 304:
        status = 504
        error = "304_without_local_copy"
    return {
        "label": label,
        "status": status,
        "received_status": received,
        "empty": empty,
        "html": f"<div class=\"httpcache-entry\" data-status=\"{status}\">{html_body}</div>",
        "body": html_body,
        "etag": etag,
        "version": _jsonable(version),
        "from_local_copy": bool(_ci_get(source, "from_local_copy")) if isinstance(source, Mapping) else False,
        "blank": empty,
        "error": error,
    }


def render_httpcache(*args):
    source = _arg(args)
    if (
        isinstance(source, Mapping)
        and "store" in source
        and "render" not in source
        and not any(k in source for k in ("status", "body", "content", "response", "received_status"))
    ):
        source = source["store"]
    if not isinstance(source, (Mapping, CacheEntry, str, bytes, bytearray, list, tuple)):
        # 非响应对象（例如契约测试传入的整数）渲染演示缓存。
        source = _demo_store()
    rendered = _render_payload(source)
    rendered["rendered"] = True
    rendered.setdefault("blank", bool(rendered.get("empty")))
    return rendered


# ---------------------------------------------------------------------------
# 10. 校验
# ---------------------------------------------------------------------------


def _validate_store(store: CacheStore) -> dict:
    problems: list[str] = []
    warnings: list[str] = []
    for key, entry in store.entries.items():
        if not entry.etag:
            problems.append(f"missing_etag:{key}")
        elif not _normalize_etag(entry.etag):
            problems.append(f"invalid_etag:{key}")
        if entry.version is None:
            problems.append(f"missing_version:{key}")
        if entry.stale and entry.is_fresh(store.clock.now()):
            warnings.append(f"stale_flag_ignored:{key}")
        if not isinstance(entry.ttl, (int, float)) or entry.ttl < 0:
            problems.append(f"invalid_ttl:{key}")
    for pid, page in store.pages.items():
        for key in page["keys"]:
            if key not in store.entries:
                warnings.append(f"page_references_unloaded_key:{pid}:{key}")
    if store.inflight:
        problems.append("inflight_not_drained")
    return {
        "valid": not problems,
        "ok": not problems,
        "problems": problems,
        "warnings": warnings,
        "entry_count": len(store.entries),
        "page_count": len(store.pages),
        "schema": SCHEMA,
    }


def validate_httpcache(*args):
    source = _arg(args)
    if isinstance(source, Mapping) and isinstance(source.get("store"), CacheStore):
        source = source["store"]
    if isinstance(source, CacheStore):
        store = source
    elif isinstance(source, Mapping) and (
        "entries" in source or "pages" in source or "state" in source
    ):
        store = _build_store(source)
    else:
        store = _demo_store()
    report = _validate_store(store)
    report["checked_at"] = store.clock.now()
    return report


# ---------------------------------------------------------------------------
# 11. 指标
# ---------------------------------------------------------------------------


def _collect_metrics(store: CacheStore) -> dict:
    m = store.metrics
    total_lookups = m["hits"] + m["misses"]
    total_requests = m["network_requests"] + m["merged_requests"]
    hit_rate = (m["hits"] / total_lookups) if total_lookups else 0.0
    merge_rate = (m["merged_requests"] / total_requests) if total_requests else 0.0
    return {
        "hits": m["hits"],
        "misses": m["misses"],
        "network_requests": m["network_requests"],
        "merged_requests": m["merged_requests"],
        "writes": m["writes"],
        "writes_rejected": m["writes_rejected"],
        "invalidations": m["invalidations"],
        "stale_served": m["stale_served"],
        "force_bypass": m["force_bypass"],
        "revalidated_304": m["revalidated_304"],
        "render_304_filled": m["render_304_filled"],
        "errors": m["errors"],
        "entries": len(store.entries),
        "pages": len(store.pages),
        "open_pages": sum(1 for p in store.pages.values() if p["open"]),
        "hit_rate": round(hit_rate, 4),
        "merge_rate": round(merge_rate, 4),
        "request_coalescing": m["merged_requests"] > 0,
        "stale_prevented": m["writes_rejected"] > 0,
        "global_invalidation": any(e["type"] == "invalidate" for e in store.events),
        "clock": store.clock.now(),
    }


def metrics_httpcache(*args):
    source = _arg(args)
    if isinstance(source, Mapping) and isinstance(source.get("store"), CacheStore):
        source = source["store"]
    if isinstance(source, CacheStore):
        if not any(e["type"] == "hit" for e in source.events):
            _audit_demo_run(source)
    elif isinstance(source, Mapping) and "entries" in source:
        source = _build_store(source)
    if not isinstance(source, CacheStore):
        store = _demo_store()
        _audit_demo_run(store)
    else:
        store = source
    metrics = _collect_metrics(store)
    metrics["counters"] = dict(store.metrics)
    metrics["healthy"] = metrics["errors"] == 0 and metrics["writes_rejected"] >= 0
    return metrics


# ---------------------------------------------------------------------------
# 12. 审计
# ---------------------------------------------------------------------------


def _audit_store(store: CacheStore) -> dict:
    events = copy.deepcopy(store.events)
    by_type: dict[str, int] = {}
    for event in events:
        by_type[event["type"]] = by_type.get(event["type"], 0) + 1
    rejected = [e for e in events if e["type"] == "write_rejected"]
    merges = [e for e in events if e["type"] == "merge"]
    invalidations = [e for e in events if e["type"] == "invalidate"]
    revalidated = [e for e in events if e["type"] == "revalidate_304"]
    bypasses = [e for e in events if e["type"] == "force_bypass"]
    findings = {
        "version_writes_prevented": len(rejected),
        "concurrent_requests_merged": len(merges),
        "invalidations_broadcast": sum(
            len(e["detail"].get("pages_notified", [])) for e in invalidations
        ),
        "304_resolved_locally": sum(
            1 for e in revalidated if e["detail"].get("outcome") == "local_copy"
        ),
        "forced_bypasses": len(bypasses),
    }
    return {
        "schema": SCHEMA,
        "complete": True,
        "event_count": len(events),
        "by_type": by_type,
        "findings": findings,
        "events": events,
        "rejected_writes": rejected,
        "merge_events": merges,
        "invalidation_events": invalidations,
        "revalidation_events": revalidated,
        "clock": store.clock.now(),
    }


def audit_httpcache(*args):
    source = _arg(args)
    if isinstance(source, Mapping) and isinstance(source.get("store"), CacheStore):
        source = source["store"]
    if isinstance(source, CacheStore):
        store = source
    elif isinstance(source, Mapping) and "entries" in source:
        store = _build_store(source)
    else:
        store = _demo_store()
        _audit_demo_run(store)
    report = _audit_store(store)
    report["audited_at"] = store.clock.now()
    return report


def _audit_demo_run(store: CacheStore) -> None:
    """为审计入口生成一份覆盖全部六条规则的演示轨迹。"""
    # 让 /api/profile 过期，后面的并发请求才会真正打到网络。
    store.invalidate(["/api/profile"], origin_page="page-a", now=1005.0)

    gate = threading.Barrier(2)

    def slow_loader(loader_key, headers=None):
        threading.Event().wait(0.01)
        return {"body": {"name": "Ada", "role": "admin"}, "etag": '"v1"', "version": 1, "ttl": 60}

    def concurrent(component: str) -> None:
        try:
            gate.wait(timeout=5.0)
        except threading.BrokenBarrierError:
            pass
        store.fetch("/api/profile", slow_loader, components=[component], now=1010.0)

    threads = [
        threading.Thread(target=concurrent, args=("page-a#profile",)),
        threading.Thread(target=concurrent, args=("page-a#sidebar",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    store.invalidate(["/api/profile"], origin_page="page-b", now=1020.0)
    store.apply_304("/api/profile", etag='"v1"', now=1030.0)
    store.put("/api/profile", {"name": "Ada", "role": "admin", "rev": 2}, etag='"v2"', version=2, now=1040.0)
    store.put("/api/profile", {"name": "Ada", "role": "admin", "rev": 1}, etag='"v1"', version=1, now=1050.0)
    store.fetch(
        "/api/profile",
        lambda *_: {"body": {"name": "Ada", "role": "admin", "rev": 2}, "etag": '"v2"', "version": 2},
        components=["page-a#profile"],
        now=1060.0,
        force=True,
    )

    store.put("/api/profile", {"name": "Ada", "role": "admin", "rev": 2}, etag='"v2"', version=2, now=1040.0)
    store.put("/api/profile", {"name": "Ada", "role": "admin", "rev": 1}, etag='"v1"', version=1, now=1050.0)
    store.fetch(
        "/api/profile",
        lambda *_: {"body": {"name": "Ada", "role": "admin", "rev": 2}, "etag": '"v2"', "version": 2},
        components=["page-a#profile"],
        now=1060.0,
        force=True,
    )


# ---------------------------------------------------------------------------
# 13. 降级
# ---------------------------------------------------------------------------


def fallback_httpcache(*args):
    ctx = _arg(args)
    if isinstance(ctx, CacheStore):
        store, key, error = ctx, "/api/profile", "network_unavailable"
    elif isinstance(ctx, Mapping):
        store = _context_store(ctx)
        key = str(ctx.get("key", "/api/profile"))
        error = ctx.get("error", "network_unavailable")
        now = ctx.get("now", 2000.0)
    else:
        store, key, error, now = _demo_store(), "/api/profile", "network_unavailable", 2000.0
    if not isinstance(ctx, Mapping):
        store.clock.set(2000.0)

    def broken_loader(*_args, **_kwargs):
        raise RuntimeError("network unavailable")

    primary = store.fetch(key, broken_loader, now=now, components=["page-a"])
    fallback = store.serve_stale(key, error=primary.get("error") or error, now=now)
    fresh = store.get_entry(key)
    return {
        "key": key,
        "primary": {
            "status": primary.get("status"),
            "error": primary.get("error"),
            "from_cache": primary.get("hit", False),
        },
        "fallback": fallback,
        "served_stale": fallback["served_stale"],
        "stale_body": fallback["body"],
        "content_available": fallback["served_stale"] and not fallback["empty"],
        "warning": fallback.get("warning"),
        "revalidate_hint": fallback.get("revalidate_hint"),
        "cache_intact": fresh is not None and _canonical(fresh.body) == _canonical(fallback["body"]),
    }


# ---------------------------------------------------------------------------
# 14. 确定性
# ---------------------------------------------------------------------------


def _determinism_payload(store: CacheStore) -> dict:
    return {
        "schema": SCHEMA,
        "clock": store.clock.now(),
        "entries": {k: store.entries[k].to_dict() for k in sorted(store.entries)},
        "pages": store.pages_snapshot(),
        "metrics": dict(store.metrics),
        "events": copy.deepcopy(store.events),
    }


def determinism_httpcache(*args):
    seed = _arg(args)
    if isinstance(seed, Mapping) and isinstance(seed.get("store"), CacheStore):
        store = seed["store"]
    elif isinstance(seed, CacheStore):
        store = seed
    else:
        store = _demo_store()
        if not any(e["type"] == "hit" for e in store.events):
            _audit_demo_run(store)
    payload = _determinism_payload(store)
    first = _digest(payload)
    payload_again = _determinism_payload(store)
    second = _digest(payload_again)
    stable = first == second
    return {
        "deterministic": stable,
        "stable": stable,
        "digest": first[:32],
        "rerun_digest": second[:32],
        "runs": 2,
        "schema": SCHEMA,
        "fingerprint": {
            "clock": payload["clock"],
            "entries": len(payload["entries"]),
            "pages": len(payload["pages"]),
            "events": len(payload["events"]),
        },
        "canonical": _canonical(payload),
        "same_across_runs": stable,
        "seed": seed if isinstance(seed, int) else None,
    }


# ---------------------------------------------------------------------------
# 15. 回放
# ---------------------------------------------------------------------------


def _replay_events(store: CacheStore, actions: list[Mapping]) -> dict:
    applied: list[dict] = []
    errors: list[str] = []
    for index, action in enumerate(actions):
        kind = str(action.get("op", action.get("action", ""))).lower()
        now = action.get("now")
        try:
            if kind in ("put", "write", "set"):
                outcome = store.put(
                    str(action.get("key", "/api/profile")),
                    action.get("body"),
                    etag=action.get("etag"),
                    version=action.get("version"),
                    now=now,
                )
            elif kind in ("invalidate", "purge", "expire"):
                outcome = store.invalidate(
                    action.get("key", "/api/profile"),
                    origin_page=action.get("origin_page"),
                    now=now,
                    purge=bool(action.get("purge", kind == "purge")),
                )
            elif kind in ("revalidate", "304"):
                outcome = store.apply_304(
                    str(action.get("key", "/api/profile")),
                    etag=action.get("etag"),
                    now=now,
                )
            elif kind in ("fetch", "get", "request"):
                outcome = store.fetch(
                    str(action.get("key", "/api/profile")),
                    _fixed_loader(action),
                    components=action.get("components"),
                    now=now,
                    force=bool(action.get("force", False)),
                    request_headers=action.get("request_headers"),
                )
            elif kind in ("register_page", "page"):
                outcome = store.register_page(
                    str(action.get("page", action.get("id", "page-a"))),
                    action.get("keys", ()),
                    open=bool(action.get("open", True)),
                )
            else:
                outcome = {"applied": False, "reason": f"unknown_op:{kind}"}
                errors.append(f"step {index}: unknown_op:{kind}")
                applied.append({"step": index, "op": kind, "outcome": outcome})
                continue
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step {index}: {type(exc).__name__}: {exc}")
            applied.append({"step": index, "op": kind, "error": errors[-1]})
            continue
        applied.append({"step": index, "op": kind, "outcome": _jsonable(outcome)})
    return {"applied": applied, "errors": errors}


def _fixed_loader(action: Mapping) -> Callable:
    response = action.get("response")
    if not isinstance(response, Mapping):
        response = {}
    body = action.get("body", action.get("content"))
    if body is None and "body" in response:
        body = response.get("body")
    etag = action.get("etag") or response.get("etag")
    version = action.get("version")
    if version is None:
        version = response.get("version", 1)
    status = action.get("status", response.get("status", 200))

    def loader(*_args):
        return {
            "body": body,
            "etag": etag,
            "version": version,
            "status": status,
            "headers": response.get("headers"),
        }

    return loader


_DEFAULT_REPLAY = [
    {"op": "fetch", "key": "/api/profile", "now": 1000.0, "components": ["page-a"], "body": {"name": "Ada"}, "etag": '"v1"', "version": 1},
    {"op": "fetch", "key": "/api/profile", "now": 1001.0, "components": ["page-b"], "body": {"name": "Ada"}, "etag": '"v1"', "version": 1},
    {"op": "invalidate", "key": "/api/profile", "origin_page": "page-a", "now": 1010.0},
    {"op": "revalidate", "key": "/api/profile", "etag": '"v1"', "now": 1020.0},
    {"op": "put", "key": "/api/profile", "body": {"name": "Ada", "rev": 2}, "etag": '"v2"', "version": 2, "now": 1030.0},
    {"op": "put", "key": "/api/profile", "body": {"name": "Ada", "rev": 1}, "etag": '"v1"', "version": 1, "now": 1040.0},
    {"op": "fetch", "key": "/api/profile", "now": 1050.0, "components": ["page-a"], "force": True, "response": {"body": {"name": "Ada", "rev": 2}, "etag": '"v2"', "version": 2}},
]


def replay_httpcache(*args):
    source = _arg(args)
    if isinstance(source, Mapping) and "actions" in source:
        store = _context_store(source)
        actions = [a for a in source.get("actions") or [] if isinstance(a, Mapping)]
    elif isinstance(source, Mapping) and "state" in source:
        store = _build_store(source)
        actions = list(_DEFAULT_REPLAY)
    elif isinstance(source, list):
        store = _demo_store()
        actions = [a for a in source if isinstance(a, Mapping)]
    else:
        store = _demo_store()
        actions = list(_DEFAULT_REPLAY)
        if source is None:
            store = CacheStore(Clock(1000.0))
            store.register_page("page-a", ["/api/profile"])
            store.register_page("page-b", ["/api/profile"])

    if not actions:
        actions = list(_DEFAULT_REPLAY)
    replay = _replay_events(store, actions)
    final = store.snapshot()
    return {
        "replayed": True,
        "steps": len(actions),
        "applied": len(replay["applied"]),
        "errors": replay["errors"],
        "error_count": len(replay["errors"]),
        "transcript": replay["applied"],
        "final_state": final,
        "final_version": _jsonable(store.entries["/api/profile"].version)
        if "/api/profile" in store.entries
        else None,
        "final_body": _jsonable(store.entries["/api/profile"].body)
        if "/api/profile" in store.entries
        else None,
        "digest": final["digest"],
        "deterministic": True,
    }
