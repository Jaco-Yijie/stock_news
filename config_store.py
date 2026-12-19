from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from classifier import extract_rule_keywords, normalize_event_rules, normalize_rule
from paths import DATA_DIR
from sectors import EVENT_TO_SECTORS, EXTERNAL_EVENTS, SECTORS
from supabase_store import SupabaseConfigStore, load_supabase_credentials


SECTORS_CONFIG_PATH = DATA_DIR / "sectors_config.json"
EVENTS_CONFIG_PATH = DATA_DIR / "events_config.json"
SECTORS_CONFIG_KEY = "sectors_config"
EVENTS_CONFIG_KEY = "events_config"


def _get_config_store() -> SupabaseConfigStore | None:
    credentials = load_supabase_credentials()
    if credentials is None:
        return None
    return SupabaseConfigStore(credentials[0], credentials[1])


class ConfigUnavailableError(RuntimeError):
    """已配置 Supabase，但这次读不到远端配置（网络抖动、5xx 等）。"""


def _load_remote_config(config_key: str) -> Any | None:
    """从 Supabase 读取配置；未配置或表尚未创建时返回 None（退回本地）。

    读取失败不能当成「远端没有配置」：退回本地默认配置后，自定义事件类别的
    缓存会被判为「缺少规则」而删除，编辑配置还会用本地内容覆盖远端。
    """
    store = _get_config_store()
    if store is None:
        return None
    try:
        value = store.get_value(config_key)
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404:  # app_config 表尚未创建
            return None
        raise ConfigUnavailableError(
            f"远端配置暂时读取失败（{type(exc).__name__}）"
        ) from None
    if not value:
        return None
    return json.loads(value)


def _save_remote_config(config_key: str, payload: Any) -> None:
    """写入 Supabase 配置；未配置时跳过，写入失败向上抛出让界面提示。"""
    store = _get_config_store()
    if store is None:
        return
    store.set_value(config_key, json.dumps(payload, ensure_ascii=False))


def _migrate_remote_config(config_key: str, payload: Any) -> None:
    store = _get_config_store()
    if store is None:
        return
    try:
        store.set_value(config_key, json.dumps(payload, ensure_ascii=False), overwrite=False)
    except Exception:
        pass


def _clean_name(value: str) -> str:
    return str(value or "").strip()


def _clean_keywords(keywords: list[str] | tuple[str, ...] | None) -> list[str]:
    cleaned: list[str] = []
    for keyword in keywords or []:
        item = _clean_name(keyword)
        if item and item not in cleaned:
            cleaned.append(item)
    return cleaned


def _normalize_mapping(data: Any) -> dict[str, list[str]]:
    if not isinstance(data, dict):
        raise ValueError("配置内容必须是对象")

    normalized: dict[str, list[str]] = {}
    for name, keywords in data.items():
        clean_name = _clean_name(name)
        if not clean_name:
            continue
        if isinstance(keywords, str):
            keyword_list = [keywords]
        elif isinstance(keywords, list | tuple):
            keyword_list = list(keywords)
        else:
            keyword_list = []
        normalized[clean_name] = _clean_keywords(keyword_list)
    return normalized


def extract_sector_keywords(value: Any) -> list[str]:
    if isinstance(value, dict):
        keywords = value.get("keywords", value.get("KEYWORDS", []))
        return _clean_keywords(keywords if isinstance(keywords, list | tuple) else [keywords])
    if isinstance(value, str):
        return _clean_keywords([value])
    if isinstance(value, list | tuple):
        return _clean_keywords(value)
    return []


def extract_sector_rule_id(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    for key in ("rule_id", "classification_rule", "risk_filter", "category_key"):
        rule_id = _clean_name(value.get(key, ""))
        if rule_id:
            return rule_id
    return ""


def _normalize_sector_value(value: Any) -> list[str] | dict[str, Any]:
    keywords = extract_sector_keywords(value)
    rule_id = extract_sector_rule_id(value)
    if isinstance(value, dict) or rule_id:
        normalized: dict[str, Any] = {"keywords": keywords}
        if rule_id:
            normalized["rule_id"] = rule_id
        return normalized
    return keywords


def _normalize_sectors_payload(data: Any) -> dict[str, list[str] | dict[str, Any]]:
    if not isinstance(data, dict):
        raise ValueError("板块配置内容必须是对象")

    normalized: dict[str, list[str] | dict[str, Any]] = {}
    for name, value in data.items():
        clean_name = _clean_name(name)
        if clean_name:
            normalized[clean_name] = _normalize_sector_value(value)
    return normalized


def _replace_sector_keywords(value: Any, keywords: list[str]) -> list[str] | dict[str, Any]:
    normalized_keywords = _clean_keywords(keywords)
    rule_id = extract_sector_rule_id(value)
    if isinstance(value, dict) or rule_id:
        updated: dict[str, Any] = {"keywords": normalized_keywords}
        if rule_id:
            updated["rule_id"] = rule_id
        return updated
    return normalized_keywords


def _normalize_events_payload(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("事件配置内容必须是对象")

    external_events = data.get("external_events", data.get("EXTERNAL_EVENTS", {}))
    event_to_sectors = data.get("event_to_sectors", data.get("EVENT_TO_SECTORS", {}))
    return {
        "external_events": normalize_event_rules(external_events),
        "event_to_sectors": _normalize_mapping(event_to_sectors),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def default_sectors_config() -> dict[str, list[str] | dict[str, Any]]:
    return deepcopy(SECTORS)


def default_events_config() -> dict[str, Any]:
    return {
        "external_events": deepcopy(EXTERNAL_EVENTS),
        "event_to_sectors": deepcopy(EVENT_TO_SECTORS),
    }


def _load_local_sectors_config() -> dict[str, list[str] | dict[str, Any]]:
    if not SECTORS_CONFIG_PATH.exists():
        sectors = default_sectors_config()
        _write_json(SECTORS_CONFIG_PATH, _normalize_sectors_payload(sectors))
        return sectors

    data = json.loads(SECTORS_CONFIG_PATH.read_text(encoding="utf-8"))
    return _normalize_sectors_payload(data)


def load_sectors_config() -> dict[str, list[str] | dict[str, Any]]:
    remote = _load_remote_config(SECTORS_CONFIG_KEY)
    if remote is not None:
        return _normalize_sectors_payload(remote)

    sectors = _load_local_sectors_config()
    # Supabase 已配置但还没有该配置时，把本地/默认配置迁移上去
    _migrate_remote_config(SECTORS_CONFIG_KEY, _normalize_sectors_payload(sectors))
    return sectors


_sector_snapshot: ContextVar[dict | None] = ContextVar("sector_snapshot", default=None)


@contextmanager
def sector_snapshot():
    """一次任务复用同一份配置，独立调用工具时仍可看到最新配置。"""
    if _sector_snapshot.get() is not None:
        yield
        return
    token = _sector_snapshot.set({})
    try:
        yield
    finally:
        _sector_snapshot.reset(token)


def active_sectors(*, local_only: bool = False) -> dict[str, Any]:
    snapshot = _sector_snapshot.get()
    if snapshot is not None and "sectors" in snapshot:
        return snapshot["sectors"]
    if local_only:
        sectors = (_load_local_sectors_config() if SECTORS_CONFIG_PATH.exists()
                   else default_sectors_config())
    else:
        sectors = load_sectors_config()
    if snapshot is not None:
        snapshot["sectors"] = sectors
    return sectors


def unknown_event_sectors(
    sectors: dict[str, Any], mapping: dict[str, list[str]],
) -> dict[str, list[str]]:
    return {event: sorted(missing) for event, names in mapping.items()
            if (missing := set(names) - set(sectors))}


def try_load_sectors_config(
    *, strict: bool = False
) -> tuple[dict[str, list[str] | dict[str, Any]], str | None]:
    """strict=True 时远端读取失败会抛 ConfigUnavailableError，供会写缓存的任务中止。"""
    try:
        return load_sectors_config(), None
    except ConfigUnavailableError:
        if strict:
            raise
        return default_sectors_config(), "远端板块关键词配置暂时读取失败，已临时使用默认配置"
    except Exception as exc:
        return default_sectors_config(), f"读取板块关键词配置失败，已使用默认配置：{type(exc).__name__}"


def save_sectors_config(sectors: dict[str, Any]) -> None:
    payload = _normalize_sectors_payload(sectors)
    _write_json(SECTORS_CONFIG_PATH, payload)
    _save_remote_config(SECTORS_CONFIG_KEY, payload)


def reset_sectors_config() -> dict[str, list[str] | dict[str, Any]]:
    sectors = default_sectors_config()
    save_sectors_config(sectors)
    return sectors


def add_keyword(sector_name: str, keyword: str) -> dict[str, list[str] | dict[str, Any]]:
    sector_name = _clean_name(sector_name)
    keyword = _clean_name(keyword)
    if not sector_name:
        raise ValueError("板块名称不能为空")
    if not keyword:
        raise ValueError("关键词不能为空")

    sectors = load_sectors_config()
    sectors.setdefault(sector_name, [])
    keywords = extract_sector_keywords(sectors[sector_name])
    if keyword not in keywords:
        keywords.append(keyword)
    sectors[sector_name] = _replace_sector_keywords(sectors[sector_name], keywords)
    save_sectors_config(sectors)
    return sectors


def remove_keyword(sector_name: str, keyword: str) -> dict[str, list[str] | dict[str, Any]]:
    sector_name = _clean_name(sector_name)
    keyword = _clean_name(keyword)
    sectors = load_sectors_config()
    if sector_name in sectors:
        sectors[sector_name] = _replace_sector_keywords(
            sectors[sector_name],
            [item for item in extract_sector_keywords(sectors[sector_name]) if item != keyword],
        )
    save_sectors_config(sectors)
    return sectors


def add_sector(sector_name: str, keywords: list[str]) -> dict[str, list[str] | dict[str, Any]]:
    sector_name = _clean_name(sector_name)
    if not sector_name:
        raise ValueError("板块名称不能为空")

    sectors = load_sectors_config()
    existing_value = sectors.get(sector_name, [])
    sectors[sector_name] = _replace_sector_keywords(
        existing_value,
        [*extract_sector_keywords(existing_value), *keywords],
    )
    save_sectors_config(sectors)
    return sectors


def remove_sector(sector_name: str) -> dict[str, list[str] | dict[str, Any]]:
    sector_name = _clean_name(sector_name)
    sectors = load_sectors_config()
    sectors.pop(sector_name, None)
    save_sectors_config(sectors)
    return sectors


def _load_local_events_config() -> dict[str, Any]:
    if not EVENTS_CONFIG_PATH.exists():
        events_config = default_events_config()
        _write_json(
            EVENTS_CONFIG_PATH,
            {
                "external_events": normalize_event_rules(events_config["external_events"]),
                "event_to_sectors": _normalize_mapping(events_config["event_to_sectors"]),
            },
        )
        return events_config

    data = json.loads(EVENTS_CONFIG_PATH.read_text(encoding="utf-8"))
    return _normalize_events_payload(data)


def load_events_config() -> dict[str, Any]:
    remote = _load_remote_config(EVENTS_CONFIG_KEY)
    if remote is not None:
        return _normalize_events_payload(remote)

    events_config = _load_local_events_config()
    _migrate_remote_config(
        EVENTS_CONFIG_KEY,
        {
            "external_events": normalize_event_rules(events_config["external_events"]),
            "event_to_sectors": _normalize_mapping(events_config["event_to_sectors"]),
        },
    )
    return events_config


def try_load_events_config(*, strict: bool = False) -> tuple[dict[str, Any], str | None]:
    """strict=True 时远端读取失败会抛 ConfigUnavailableError，供会写缓存的任务中止。"""
    try:
        return load_events_config(), None
    except ConfigUnavailableError:
        if strict:
            raise
        return default_events_config(), "远端外部事件配置暂时读取失败，已临时使用默认配置"
    except Exception as exc:
        return default_events_config(), f"读取外部事件配置失败，已使用默认配置：{type(exc).__name__}"


def save_events_config(
    external_events: dict[str, list[Any]],
    event_to_sectors: dict[str, list[str]],
) -> None:
    payload = {
        "external_events": normalize_event_rules(external_events),
        "event_to_sectors": _normalize_mapping(event_to_sectors),
    }
    _write_json(EVENTS_CONFIG_PATH, payload)
    _save_remote_config(EVENTS_CONFIG_KEY, payload)


def reset_events_config() -> dict[str, Any]:
    events_config = default_events_config()
    save_events_config(
        events_config["external_events"],
        events_config["event_to_sectors"],
    )
    return events_config


def add_event_keyword(event_category: str, keyword: str) -> dict[str, Any]:
    event_category = _clean_name(event_category)
    keyword = _clean_name(keyword)
    if not event_category:
        raise ValueError("事件类别不能为空")
    if not keyword:
        raise ValueError("事件关键词不能为空")

    events_config = load_events_config()
    external_events = events_config["external_events"]
    external_events.setdefault(event_category, [])
    if keyword not in extract_rule_keywords(external_events[event_category]):
        external_events[event_category].extend(
            normalize_event_rules({event_category: [keyword]}).get(event_category, [])
        )
    save_events_config(external_events, events_config["event_to_sectors"])
    return events_config


def remove_event_keyword(event_category: str, keyword: str) -> dict[str, Any]:
    event_category = _clean_name(event_category)
    keyword = _clean_name(keyword)
    events_config = load_events_config()
    external_events = events_config["external_events"]
    if event_category in external_events:
        updated_rules: list[dict[str, Any]] = []
        for item in external_events[event_category]:
            rule = normalize_rule(item)
            if rule is None:
                continue
            rule["positiveKeywords"] = [
                positive_keyword
                for positive_keyword in rule["positiveKeywords"]
                if positive_keyword != keyword
            ]
            if rule["positiveKeywords"]:
                updated_rules.append(rule)
        external_events[event_category] = updated_rules
    save_events_config(external_events, events_config["event_to_sectors"])
    return events_config


def add_event_category(
    event_category: str,
    keywords: list[str],
    related_sectors: list[str] | None = None,
) -> dict[str, Any]:
    event_category = _clean_name(event_category)
    if not event_category:
        raise ValueError("事件类别不能为空")

    events_config = load_events_config()
    external_events = events_config["external_events"]
    event_to_sectors = events_config["event_to_sectors"]
    external_events[event_category] = normalize_event_rules(
        {event_category: [*external_events.get(event_category, []), *keywords]}
    ).get(event_category, [])
    if related_sectors is not None:
        event_to_sectors[event_category] = _clean_keywords(related_sectors)
    save_events_config(external_events, event_to_sectors)
    return events_config


def remove_event_category(event_category: str) -> dict[str, Any]:
    event_category = _clean_name(event_category)
    events_config = load_events_config()
    external_events = events_config["external_events"]
    event_to_sectors = events_config["event_to_sectors"]
    external_events.pop(event_category, None)
    event_to_sectors.pop(event_category, None)
    save_events_config(external_events, event_to_sectors)
    return events_config


def update_event_related_sectors(
    event_category: str,
    related_sectors: list[str],
) -> dict[str, Any]:
    event_category = _clean_name(event_category)
    if not event_category:
        raise ValueError("事件类别不能为空")

    events_config = load_events_config()
    events_config["event_to_sectors"][event_category] = _clean_keywords(related_sectors)
    save_events_config(
        events_config["external_events"],
        events_config["event_to_sectors"],
    )
    return events_config
