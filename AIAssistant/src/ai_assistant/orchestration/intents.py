"""Compile the current request into a bounded set of typed, user-authorised actions."""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from typing import Any

from ai_assistant.tools.action_manifest import manifest, normalize_text, rank_actions_for_step, validate_action_params

from .helpers import is_web_search_query
from .state import Completion

DIRECT = "direct"
WEB = "web_search"
RAG = "rag_search"
UI = "application_action"
KINDS = (DIRECT, WEB, RAG, UI)
MAX_ACTIONS = 64
UNSUPPORTED = "Yêu cầu nằm ngoài phạm vi hoặc chưa rõ. Hãy nêu riêng câu hỏi hoặc thao tác Desktop cần thực hiện."
TOO_LARGE = f"Yêu cầu vượt ngân sách {MAX_ACTIONS} hành động. Hãy chia thành các nhóm nhỏ hơn."
_BLOCKED = re.compile(
    r"\b(?:shell|powershell|terminal|cmd exe|run command|execute command|chay lenh|thuc thi lenh|"
    r"git (?:diff|push|pull|commit)|(?:read|find|list|write|patch|edit|delete|modify|create) (?:a |the )?(?:files?|code|directory)|"
    r"(?:doc|liet ke|sua|xoa|viet|ghi|tao) (?:ma nguon|file|tep|thu muc|code)|transfer to|fix the crash)\b"
)
_INTERNAL = re.compile(
    r"\b(?:cong ty|noi bo|du an|nhan su|nghi phep|gio lam|thoi gian lam viec|dai ngo|luong thuong|"
    r"bao hiem|chinh sach|tai lieu|teamlead|devmanager|company|internal|project|leave policy|working hours|benefits|"
    r"repository|codebase|rag index|trong file|noi quy|phuc loi|gio lam viec)\b"
)
_GENERAL = re.compile(
    r"\b(?:la gi|khai niem|dinh nghia|giai thich|so sanh|so voi|su dung nhu (?:the nao|nao)|"
    r"how (?:to|does|do)|what (?:is|are)|explain|compare|difference between|cach|huong dan|nhu the nao|"
    r"translate|dich (?:cau|doan|van ban))\b"
)
_NEGATED = re.compile(r"\b(?:dung co|khong (?:duoc |can |hay )?|do not |don t |never )")
_SEQUENCE = re.compile(r"\s+(rồi|sau đó|tiếp theo|and then|then)\s+", re.I)
_LIST = re.compile(r"\s*(?:[;\n]+|,(?!\d)|(?<=\?)\s+)\s*")
_JOIN = re.compile(r"\s+(?:và|and)\s+", re.I)
_POLITE = r"(?:giup toi|hay|please|vui long|cho toi)"
_POST_VERB_POLITE = r"(?:giup toi|cho toi)"
_DesktopMatch = tuple[list[dict[str, Any]], tuple[str, ...], str]
_ROUTE = """Classify each request string for a desktop AI assistant. The user sends a JSON array of one or more strings. Return ONLY one JSON object with no markdown:
{"steps":["<exact copy of input>"],"step_kinds":["<one label>"],"requires_plan":false}
Field rules:
- steps: copy every input string exactly, in the same order. Never replace a string with "...".
- step_kinds: exactly one label per input string, in the same order. Each label is exactly one of: rag_search, direct, web_search, application_action.
- requires_plan: true only when the input contains two or more strings; false for one string.
Labels:
- rag_search: the answer needs THIS project, repository, codebase or private company data: project features, source code, file paths and file contents, configuration, architecture, services, roles, employees, internal policies. Vietnamese cues: "dự án này", "trong file", "repository này", "công ty", "nhân sự", "chính sách". Questions asking where something is located, stored, configured or defined in this project, or asking to inspect/find bugs in a source file such as src/core/AppConstants.h, are ALWAYS rag_search.
- direct: stable general knowledge, definitions, explanations, comparisons, how-to questions, greetings, thanks, translation or writing help, independent of private data. Questions about AI, RAG, agents or models as general concepts are direct. For example "RAG là gì?" is direct while "RAG index của dự án lưu ở đâu?" is rag_search.
- web_search: current, latest or changing public information: news, prices, exchange rates, schedules, releases, software versions, or explicit online verification. Questions containing "mới nhất", "hiện nay", "hôm nay", "latest", "current", "today", "online" are web_search, never direct.
- application_action: a direct command to operate the desktop application UI or workflow: open a screen, window or viewer; load or import an image, point cloud or 3D model; start or run a 3D reconstruction pipeline, segmentation or tracking; install AI; switch the UI language. A how-to question is not a command.
- Unsupported shell, Git or file-editing tasks (run command, edit file, git push) return empty arrays.
Examples:
Input: ["Cảm ơn bạn"] -> {"steps":["Cảm ơn bạn"],"step_kinds":["direct"],"requires_plan":false}
Input: ["Dự án này có chức năng gì?"] -> {"steps":["Dự án này có chức năng gì?"],"step_kinds":["rag_search"],"requires_plan":false}
Input: ["Mở trình xem mô hình 3D"] -> {"steps":["Mở trình xem mô hình 3D"],"step_kinds":["application_action"],"requires_plan":false}
Input: ["Giá Bitcoin hiện tại là bao nhiêu?"] -> {"steps":["Giá Bitcoin hiện tại là bao nhiêu?"],"step_kinds":["web_search"],"requires_plan":false}
Input: ["NLP là gì?", "Mở trình xem mô hình 3D"] -> {"steps":["NLP là gì?","Mở trình xem mô hình 3D"],"step_kinds":["direct","application_action"],"requires_plan":true}
"""


@lru_cache(maxsize=32)
def _workflow_names(aliases: tuple[str, ...]) -> frozenset[str]:
    """Cache only public manifest aliases. Requests never enter this cache."""
    return frozenset(map(normalize_text, aliases))


@lru_cache(maxsize=32)
def _intent_labels(intents: tuple[str, ...]) -> dict[str, str]:
    """Cache only public manifest phrases. Requests never enter this cache."""
    return {normalize_text(phrase): phrase for phrase in reversed(intents)}


def _intent_words(phrase: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFC", phrase).casefold()))


def _display_label(phrase: str) -> str:
    return phrase[0].upper() + phrase[1:]


def _strip_polite(normalized: str) -> str:
    text = re.sub(rf"^(?:{_POLITE} )+", "", normalized)
    return re.sub(rf"^(\S+) (?:{_POST_VERB_POLITE} )+", r"\1 ", text)


def _match_desktop(text: str, prefix: str = "") -> _DesktopMatch | None:
    normalized = normalize_text(text)
    if "?" in text or text.casefold().startswith("đừng ") or _NEGATED.search(normalized):
        return None
    name = _strip_polite(normalized)
    if prefix:
        name = f"{prefix} {name}"
    for workflow in manifest().get("workflows", []):
        intents = tuple(workflow.get("intents", []))
        if name in _workflow_names((workflow["id"], *intents)):
            calls = []
            for action in workflow["actions"]:
                params, _ = validate_action_params({"action": action, "workflow_id": workflow["id"]})
                if not params:
                    return None
                calls.append(params)
            label = _intent_labels(intents).get(name)
            return calls, _intent_words(label) if label else (), _display_label(label) if label else text
    language = re.fullmatch(
        r"(?:doi|chuyen) (?:ngon ngu (?:giao dien (?:ung dung )?)?(?:sang )?|sang )tieng (anh|viet)"
        r"|(?:switch|change) (?:the )?(?:desktop )?(?:ui )?language to (english|vietnamese)", name,
    )
    if language:
        target = language[1] or language[2]
        return [{"action": "language.change", "language": "en" if target in {"anh", "english"} else "vi"}], (), text
    ranked = rank_actions_for_step(name)
    exact = [action for action, score in ranked if score == len(name.split())]
    if len(exact) != 1:
        return None
    params, _ = validate_action_params({"action": exact[0]})
    if params is None:
        return None
    entry = next(item for item in manifest()["actions"] if item["id"] == exact[0])
    label = _intent_labels(tuple(entry.get("intents", [])))[name]
    return [params], _intent_words(label), _display_label(label)


def _inherit_desktop(text: str, prev: tuple[list[dict[str, Any]], tuple[str, ...]]) -> _DesktopMatch | None:
    prev_calls, prev_words = prev
    for size in range(1, len(prev_words)):
        match = _match_desktop(text, normalize_text(" ".join(prev_words[:size])))
        if (match is not None and match[1][:size] == prev_words[:size]
                and (size == 1 or match[0] != prev_calls)):
            return match
    return None


def _resolve_clause(
    text: str, prev: tuple[list[dict[str, Any]], tuple[str, ...]] | None,
) -> tuple[str, _DesktopMatch | None]:
    normalized = normalize_text(text)
    if _BLOCKED.search(normalized):
        return "unsupported", None
    match = _match_desktop(text)
    if match is not None:
        return UI, match
    if _INTERNAL.search(normalized):
        return RAG, None
    if is_web_search_query(text, normalize_text) or re.search(
            r"\b(?:ty gia|tren web|check online|verify online|kiem tra online|gia vang|toi nay|tonight)\b", normalized):
        return WEB, None
    if _GENERAL.search(normalized) or re.fullmatch(r"hello|hi|xin chao|cam on( ban)?|thank you( for your help)?", normalized):
        return DIRECT, None
    if prev is not None:
        match = _inherit_desktop(text, prev)
        if match is not None:
            return UI, match
    if rank_actions_for_step(normalize_text(re.sub(rf"\b{_POST_VERB_POLITE}\b", " ", normalized))):
        return "unsupported", None
    return "", None


def _resolve(groups: list[tuple[str, list[int]]]) -> tuple[list[str], list[tuple[list[dict[str, Any]], str] | None]]:
    """Resolve deterministic kinds and carry a matching verb prefix across coordinated actions."""
    kinds: list[str] = []
    desktops: list[tuple[list[dict[str, Any]], str] | None] = []
    prev: tuple[list[dict[str, Any]], tuple[str, ...]] | None = None
    for text, _ in groups:
        kind, match = _resolve_clause(text, prev)
        kinds.append(kind)
        desktops.append((match[0], match[2]) if match is not None else None)
        prev = (match[0], match[1]) if match is not None else None
    return kinds, desktops


def _pieces(text: str) -> list[str]:
    """Keep one comparison or a compound subject together."""
    pieces = []
    start = 0
    paired = False
    for separator in _JOIN.finditer(text):
        head = normalize_text(text[start:separator.start()])
        tail = normalize_text(text[separator.end():]) if head.endswith("dai ngo") else ""
        if not paired and ((head.endswith("dai ngo") and tail.startswith("luong thuong"))
                           or re.search(r"\b(?:so sanh|compare|difference between)\b", head)):
            paired = True
            continue
        pieces.append(text[start:separator.start()])
        paired = False
        start = separator.end()
    return [*pieces, text[start:]]


def split_request(task: str) -> list[tuple[str, list[int]]]:
    """A sequence marker adds a barrier across all preceding clauses."""
    result: list[tuple[str, list[int]]] = []
    for chunk in _SEQUENCE.split(task.strip())[::2]:
        dependencies = list(range(len(result)))
        for item in _LIST.split(chunk):
            clause = re.sub(r"^(?:[-*]|\d+[.)]|và|and)\s+", "", item.strip(), flags=re.I)
            if clause:
                result.extend((p.strip(), dependencies) for p in _pieces(clause))
    return result


def _classify(clauses: list[str], kinds: list[str], classify: Completion) -> list[str]:
    if "unsupported" in kinds or "" not in kinds:
        return kinds
    messages = [{"role": "system", "content": _ROUTE},
                {"role": "user", "content": json.dumps(clauses, ensure_ascii=False)}]
    try:
        payload = json.loads(classify(messages, 0.0))
    except ValueError:
        return []
    if not isinstance(payload, dict) or payload.get("steps") != clauses:
        return []
    labels = payload.get("step_kinds")
    if not isinstance(labels, list) or len(labels) != len(clauses):
        return []
    # A model may classify an ambiguous question, never introduce a desktop
    # action or change the source required by an explicit request.
    return [known or label for known, label in zip(kinds, labels, strict=True)]


def compile_request(task: str, classify: Completion) -> tuple[list[dict[str, Any]], str]:
    groups = split_request(task)
    if len(groups) > MAX_ACTIONS:
        return [], TOO_LARGE
    clauses = [text for text, _ in groups]
    base_kinds, desktops = _resolve(groups)
    kinds = _classify(clauses, base_kinds, classify)
    if not kinds:
        return [], UNSUPPORTED
    actions: list[dict[str, Any]] = []
    last_ui: int | None = None
    for intent, ((text, dependencies), desktop, kind) in enumerate(zip(groups, desktops, kinds, strict=True)):
        if kind not in KINDS:
            return [], f"Yêu cầu thứ {intent + 1}. {UNSUPPORTED}"
        prerequisites = [a["step_id"] for a in actions if a["intent_id"] in dependencies]
        calls: list[dict[str, Any]] = [{"question" if kind == DIRECT else "query": text}]
        if kind == UI:
            if not desktop:
                return [], f"Yêu cầu thứ {intent + 1}. Hãy nêu rõ thao tác và màn hình Desktop."
            calls, text = desktop
        if len(actions) + len(calls) > MAX_ACTIONS:
            return [], TOO_LARGE
        for params in calls:
            index = len(actions)
            deps = list(prerequisites)
            if kind == UI and last_ui is not None and last_ui not in deps:
                deps.append(last_ui)
            if kind == UI:
                last_ui = index
            actions.append({"step_id": index, "intent_id": intent, "kind": kind, "text": text,
                            "tool": "answer_direct" if kind == DIRECT else kind,
                            "params": params, "depends_on": deps})
    return actions, ""
