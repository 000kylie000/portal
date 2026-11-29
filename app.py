#!/usr/bin/env python3
"""KYL workspace portal. One page that proxies the visualisation projects."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit

import requests
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_from_directory

import causal_faststart
import checkpoint_sync

BASE_DIR = Path(__file__).resolve().parent
KYL = BASE_DIR.parent
APP_ID = "kyl-portal"
PORT = int(os.environ.get("KYL_PORTAL_PORT", "5730"))
HOST = os.environ.get("KYL_PORTAL_HOST", "127.0.0.1")
WAN_COMPARE = KYL / "wan_fewstep" / "output" / "test20_compare"
CAUSAL_ODE_OUTPUT = KYL / "MiniMax-H3-Post-training-ref2va_tf" / "output"
CAUSAL_ODE_BENCH = Path(
    os.environ.get("PORTAL_BENCH_INPUT", KYL / "FastVideo" / "data/inference/input/comprehensive_bench")
)
SYN4K_LORA5000 = Path(
    os.environ.get("PORTAL_SYN4K_OUTPUT", KYL / "FastVideo" / "data/inference/output/comprehensive_results/syn4k_lora384_context10_5000")
)
PIKA6_BENCH = KYL / "h3_add_pika_6steplora" / "output" / "comprehensive_bench_ar_pika6"
ARPIKA6_OUTPUT = KYL / "h3_add_pika_6steplora" / "output" / "arpika6_general"
ARPIKA6_CASES = KYL / "h3_add_pika_6steplora" / "data" / "inference" / "ultravideo_shot1_1k"
ARPIKA6_IMAGES = KYL / "h3_add_pika_6steplora" / "ultravideo-shot1-firstframe-1k" / "images"
AR_FORCED4 = CAUSAL_ODE_OUTPUT / "ar_forced4step_fixt"
CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,180}$")

PROJECTS = [
    {
        "slug": "h3-480-quality",
        "title": "H3 480p 画质对照",
        "subtitle": "Flash eager 与四项优化叠加",
        "summary": "同一参考图、prompt、seed 和历史窗口的样片对照。",
        "port": None,
        "mount": "/h3-480-quality",
        "tags": ["H3", "480p", "画质"],
        "health": "/",
        "local": True,
    },
    {
        "slug": "camera",
        "title": "H3 运镜结果",
        "subtitle": "Camera test · 多场景首帧",
        "summary": "按挂载的结果目录浏览生成视频和运镜说明，并查看多场景首帧。",
        "port": 5691,
        "mount": "/camera",
        "tags": ["运镜", "多场景", "标注"],
        "health": "/",
    },
    {
        "slug": "vidscan",
        "title": "Vidscan 核对",
        "subtitle": "算子核对 · 数据集浏览",
        "summary": "核对 Hard/Soft 指标和转场，并按源数据集抽片预览。",
        "port": 5681,
        "mount": "/vidscan",
        "tags": ["算子核对", "筛选", "浏览"],
        "health": "/healthz",
    },
    {
        "slug": "idm",
        "title": "D2E IDM",
        "subtitle": "Predict vs GT · 键鼠 overlay",
        "summary": "并排播放预测和 GT，时间轴同步，下面叠键盘和鼠标。",
        "port": 5680,
        "mount": "/idm",
        "tags": ["IDM", "键鼠", "同步播放"],
        "health": "/",
    },
    {
        "slug": "d2e",
        "title": "D2E 并排对比",
        "subtitle": "vis_outputs · Predict / GT",
        "summary": "按 clip 对齐 vis_outputs 里的预测视频和 GT 视频。",
        "port": 5700,
        "mount": "/d2e",
        "tags": ["Predict", "GT", "视频对比"],
        "health": "/",
    },
    {
        "slug": "wdm",
        "title": "WDM-VPT Demo",
        "subtitle": "Ours vs OpenAI",
        "summary": "按文件名对齐 Ours 和 OpenAI VPT 的演示视频。",
        "port": 5686,
        "mount": "/wdm",
        "tags": ["VPT", "并排视频"],
        "health": "/",
    },
    {
        "slug": "wdm-sync",
        "title": "WDM 同步播放",
        "subtitle": "Gameplay / Inventory",
        "summary": "左右同步播放 Ours 和 OpenAI，可按帧进退。",
        "port": 5690,
        "mount": "/wdm-sync",
        "tags": ["同步播放", "逐帧"],
        "health": "/",
    },
    {
        "slug": "whitebox",
        "title": "白膜运镜",
        "subtitle": "Three.js · 场景白膜",
        "summary": "在白膜场景里回放固定轨迹的相机运动，并对照首帧。",
        "port": 5687,
        "mount": "/whitebox",
        "tags": ["Three.js", "白膜", "轨迹"],
        "health": "/api/health",
    },
    {
        "slug": "wan-compare",
        "title": "Wan few-step 对比",
        "subtitle": "Stage1 · 20 条 · step 400 / 1000 / 2300",
        "summary": "同一条 prompt 横向对比三个 checkpoint 的生成视频。页面由 portal 直接提供。",
        "port": None,
        "mount": "/wan-compare",
        "tags": ["few-step", "checkpoint", "20 条"],
        "health": "/",
        "local": True,
    },
    {
        "slug": "causal-ode",
        "title": "Causal ODE 对比",
        "subtitle": "同一条 case · 多个 checkpoint",
        "summary": "把同一测试 case 的各 checkpoint 视频并排，prompt 放在下方。新的 causalode 和 causalcd 结果目录会自动多出一列。",
        "port": None,
        "mount": "/causal-ode",
        "tags": ["Causal ODE", "checkpoint", "prompt"],
        "health": "/",
        "local": True,
    },
    {
        "slug": "causalcd-pika",
        "title": "Causal CD / Pika 对比",
        "subtitle": "AR384 base + Pika128 · CD checkpoint 对照",
        "summary": "同一测试样本并排比较原始 Pika128 和 CD 训练后的 EMA。",
        "port": None,
        "mount": "/causalcd-pika",
        "tags": ["Causal CD", "Pika", "4 / 6 步"],
        "health": "/",
        "local": True,
    },
    {
        "slug": "arpika6",
        "title": "AR + Pika 6 步",
        "subtitle": "UltraVideo 首帧 · i2va",
        "summary": "arpika6_general 里已经生成的视频，旁边是这条 case 实际使用的画面和声音 prompt。",
        "port": None,
        "mount": "/arpika6",
        "tags": ["AR", "Pika", "6-step", "prompt"],
        "health": "/",
        "local": True,
    },
]
BY_SLUG = {project["slug"]: project for project in PROJECTS}
SESSION = requests.Session()
SESSION.trust_env = False
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "content-encoding",
}
ATTR_RE = re.compile(
    r"""(?P<attr>\b(?:href|src|action|poster)\s*=\s*)(?P<q>["'])/(?!/)"""
)
CSS_URL_RE = re.compile(r"""url\(\s*(?P<q>['"]?)/(?!/)""")
JS_CALL_RE = re.compile(
    r"""(?P<call>\b(?:import|fetch)\s*\(\s*)(?P<q>["'])/(?!/)"""
)

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))


def upstream(project: dict, path: str) -> str:
    split = urlsplit(request.url)
    return urlunsplit(("http", f"127.0.0.1:{project['port']}", "/" + path.lstrip("/"), split.query, ""))


def _already_prefixed(rest: str, mount: str, quote: str) -> bool:
    slug = mount.lstrip("/")
    return rest.startswith(slug + "/") or rest.startswith(slug + quote) or rest.startswith(slug + "?")


def _prefix_match(text: str, match: re.Match, mount: str, quote_group: str) -> bool:
    return _already_prefixed(text[match.end():], mount, match.group(quote_group))


def rewrite_text(text: str, mount: str, content_type: str) -> str:
    if "text/css" in content_type:
        def css_repl(match: re.Match) -> str:
            if _prefix_match(text, match, mount, "q"):
                return match.group(0)
            return f"url({match.group('q')}{mount}/"
        return CSS_URL_RE.sub(css_repl, text)

    if "javascript" in content_type:
        def js_repl(match: re.Match) -> str:
            if _prefix_match(text, match, mount, "q"):
                return match.group(0)
            return f"{match.group('call')}{match.group('q')}{mount}/"
        return JS_CALL_RE.sub(js_repl, text)

    def attr_repl(match: re.Match) -> str:
        if _prefix_match(text, match, mount, "q"):
            return match.group(0)
        return f"{match.group('attr')}{match.group('q')}{mount}/"

    text = ATTR_RE.sub(attr_repl, text)
    script = (
        "<script>(function(){var mount=" + json.dumps(mount) + ";"
        "function fix(url){if(typeof url!=='string')return url;"
        "if(url.charAt(0)==='/'&&url.charAt(1)!=='/'&&url.indexOf(mount+'/')!==0&&url!==mount)return mount+url;"
        "return url;}"
        "var of=window.fetch;window.fetch=function(input,init){"
        "if(typeof input==='string')input=fix(input);return of.call(this,input,init);};"
        "function patch(proto,prop){if(!proto)return;var d=Object.getOwnPropertyDescriptor(proto,prop);"
        "if(!d||!d.set||d.configurable===false)return;"
        "Object.defineProperty(proto,prop,{configurable:true,enumerable:d.enumerable,get:d.get,"
        "set:function(v){d.set.call(this,fix(v));}});}"
        "patch(window.HTMLMediaElement&&HTMLMediaElement.prototype,'src');"
        "patch(window.HTMLImageElement&&HTMLImageElement.prototype,'src');"
        "var xo=XMLHttpRequest.prototype.open;"
        "XMLHttpRequest.prototype.open=function(method,url){"
        "if(typeof url==='string')arguments[1]=fix(url);return xo.apply(this,arguments);};"
        "})();</script>"
    )
    updated, count = re.subn(r"(?i)<head[^>]*>", lambda match: match.group(0) + script, text, count=1)
    if count:
        return updated
    return script + text


def proxy(project: dict, path: str) -> Response:
    if not path:
        return redirect(project["mount"] + "/", code=308)
    try:
        response = SESSION.request(
            request.method,
            upstream(project, path),
            headers={
                name: value
                for name, value in request.headers.items()
                if name.lower() not in HOP_BY_HOP and name.lower() != "host"
            } | {"Accept-Encoding": "identity"},
            data=request.get_data() if request.method not in {"GET", "HEAD"} else None,
            stream=True,
            allow_redirects=False,
            timeout=120,
        )
    except requests.RequestException as exc:
        return Response(
            f"项目服务暂不可用（端口 {project['port']}）：{exc}\n",
            status=503,
            mimetype="text/plain",
        )

    headers = [(name, value) for name, value in response.headers.items() if name.lower() not in HOP_BY_HOP]
    location = response.headers.get("Location")
    if location and location.startswith("/") and not location.startswith("//"):
        headers = [(name, value) for name, value in headers if name.lower() != "location"]
        headers.append(("Location", project["mount"] + location))
    content_type = response.headers.get("Content-Type", "").lower()
    rewrite_kind = ""
    if "text/css" in content_type:
        rewrite_kind = "text/css"
    elif "javascript" in content_type:
        rewrite_kind = "javascript"
    elif "text/html" in content_type:
        rewrite_kind = "text/html"
    if response.status_code < 400 and rewrite_kind:
        body = response.content
        text = body.decode(response.encoding or "utf-8", errors="replace")
        if rewrite_kind == "text/html" and not re.search(r"(?i)<html|<!doctype|<head", text[:4000]):
            return Response(body, status=response.status_code, headers=headers)
        text = rewrite_text(text, project["mount"], rewrite_kind)
        headers = [(name, value) for name, value in headers if name.lower() != "content-length"]
        return Response(text, status=response.status_code, headers=headers)

    def stream():
        try:
            for chunk in response.iter_content(64 * 1024):
                if chunk:
                    yield chunk
        finally:
            response.close()

    return Response(stream(), status=response.status_code, headers=headers)


def _prompt_section(text: str, name: str) -> str:
    match = re.search(
        rf"(?m)^{re.escape(name)}:\n(.*?)(?=\n[a-z0-9_]+:\n|\Z)",
        text,
        re.S,
    )
    return match.group(1).strip() if match else ""


def _version_order(item: dict) -> tuple:
    match = re.search(r"(\d+)", item["id"])
    return (int(match.group(1)) if match else 10**9, item["id"])


HIDDEN_COMPARE_DIRS = {
    "causalode_1800_fixt",
    "causalcd_1000_fixt",
    "causalcd_2000_fixt",
    "causalcd_3000_infer4",
    "causalcd_3000_infer6",
}


CAUSALCD_PIKA_BASELINE = "causalcd_384basepika_infer6"
CAUSALCD_PIKA_EMA = {
    "causalcd_ar384base_initpika100_infer4": (100, "0,12,24,36"),
    "causalcd_ar384base_initpika100_infer6": (100, "0,12,24,36,43,46"),
    "causalcd_ar384base_initpika260_infer4": (260, "0,12,24,36"),
    "causalcd_ar384base_initpika260_infer6": (260, "0,12,24,36,43,46"),
    "causalcd_ar384base_initpika_cfg760_infer4": (760, "0,12,24,36"),
    "causalcd_ar384base_initpika_400_infer4": (400, "0,12,24,36"),
    "causalcd_ar384base_initpika_560_infer4": (560, "0,12,24,36"),
    "causalcd_ar384base_initpika_cfg100_infer4": (100, "0,12,24,36"),
    "causalcd_ar384base_initpika_cfg560_infer4": (560, "0,12,24,36"),
    "causalcd_ar384base_initpika_cfg1700_infer4": (1700, "0,12,24,36"),
    "causalode_ar384base_initpika_500_infer4": (500, "0,12,24,36"),
    "causalode_ar384base_initpika_1000_infer4": (1000, "0,12,24,36"),
    "causalode_ar384base_initpika_1620_infer4": (1620, "0,12,24,36"),
    "causalode_ar384base_initpika_2000_infer4": (2000, "0,12,24,36"),
    "causalode_ar384base_initpika_3000_infer4": (3000, "0,12,24,36"),
    "causalode_ar384base_initpika_4000_infer4": (4000, "0,12,24,36"),
}


def _cd_label(name: str) -> str:
    if name in CAUSALCD_PIKA_EMA:
        step, indices = CAUSALCD_PIKA_EMA[name]
        if name.startswith("causalode_"):
            return f"AR384 base + ODE checkpoint-{step} · {indices} · fix-t"
        cfg = " CFG 3.0" if "_cfg" in name else ""
        return f"AR384 base + CD{cfg} checkpoint-{step} EMA · {indices} · fix-t"
    if name == "causalcd_384basepika_infer6":
        return "AR384 base + Pika128 · 0,12,24,36,43,46 · fix-t"
    if name == "causalcd_512basepika_infer6":
        return "Rank512 base + Pika128 · 0,12,24,36,43,46 · fix-t"
    if name == "causalcd_512base_infer6":
        return "Rank512 base · 0,12,24,36,43,46 · fix-t"
    init_pika = re.fullmatch(r"causalcd_512base_initpika(\d+)_infer6", name)
    if init_pika:
        return f"Rank512 base + init-Pika CD checkpoint-{init_pika.group(1)} · 0,12,24,36,43,46 · fix-t"
    if name == "causalcd_duo_infer4":
        return "H3 Ref2VA + Duo distill LoRA · 0,21,34,42 · fix-t"
    if name == "causalcd_duoforced_infer4":
        return "H3 Ref2VA + Duo causal-base LoRA · 0,21,34,42 · fix-t"
    if name == "causalcd_duodistill_ar384base_infer4":
        return "AR384 base + Duo distill LoRA · 0,21,34,42 · fix-t"
    arpika = re.fullmatch(r"causalcd_arpika(\d+)_infer6", name)
    if arpika:
        return f"CD arpika checkpoint-{arpika.group(1)} · 0,12,24,36,43,46"
    step = re.search(r"(\d+)", name)
    label = f"checkpoint-{step.group(1)}" if step else name
    listed = re.search(r"infer_(\d+(?:_\d+)+)", name)
    if listed:
        return f"CD {label} · {listed.group(1).replace('_', ',')}"
    infer = re.search(r"infer(\d+)", name)
    if infer:
        return f"CD {label} · {infer.group(1)}-step"
    return f"CD {label}"


def causal_ode_versions() -> list[dict]:
    ode_versions = []
    cd_versions = []
    if CAUSAL_ODE_OUTPUT.is_dir():
        for path in CAUSAL_ODE_OUTPUT.iterdir():
            if not path.is_dir() or path.name in HIDDEN_COMPARE_DIRS:
                continue
            step = re.search(r"(\d+)", path.name)
            label = f"checkpoint-{step.group(1)}" if step else path.name
            if path.name.startswith("causalode_"):
                ode_versions.append({"id": path.name, "label": label, "root": path, "layout": "ode"})
            elif path.name.startswith("causalcd_"):
                cd_versions.append({"id": path.name, "label": _cd_label(path.name), "root": path, "layout": "flat"})
    for mirror in (checkpoint_sync.MIRROR, checkpoint_sync.TEMP_MIRROR):
        if not mirror.is_dir():
            continue
        for path in mirror.iterdir():
            if not path.is_dir() or path.name in HIDDEN_COMPARE_DIRS:
                continue
            if not path.name.startswith("causalcd_") and path.name not in CAUSALCD_PIKA_EMA:
                continue
            cd_versions.append({"id": path.name, "label": _cd_label(path.name), "root": path, "layout": "flat"})
    ode_versions.sort(key=_version_order)
    cd_versions.sort(key=_version_order)
    versions = ode_versions + cd_versions
    extras = (
        {
            "id": SYN4K_LORA5000.name,
            "label": "Syn4K LoRA 384 · 5000",
            "root": SYN4K_LORA5000,
            "layout": "flat",
        },
        {
            "id": PIKA6_BENCH.name,
            "label": "AR + Pika 6-step",
            "root": PIKA6_BENCH,
            "layout": "flat",
        },
        {
            "id": AR_FORCED4.name,
            "label": "AR forced 4-step · fix-t",
            "root": AR_FORCED4,
            "layout": "ode",
        },
    )
    for extra in extras:
        if extra["root"].is_dir():
            versions.append(extra)
    return versions


def _video_file(version: dict, case_id: str) -> Path:
    if version.get("layout") == "flat":
        return version["root"] / f"{case_id}.mp4"
    return version["root"] / case_id / "output_ode.mp4"


def _reference_image(case_id: str) -> Path | None:
    if not CAUSAL_ODE_BENCH.is_dir():
        return None
    for suffix in (".png", ".jpg", ".jpeg", ".webp"):
        candidate = CAUSAL_ODE_BENCH / f"{case_id}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _case_prompt(case_id: str) -> dict:
    path = CAUSAL_ODE_BENCH / f"{case_id}.json"
    empty = {"subject": "", "chunks": [], "missing": True}
    if not path.is_file():
        return empty
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if isinstance(payload, str):
        chunks = [payload]
    elif isinstance(payload, list):
        chunks = [str(item) for item in payload]
    else:
        chunks = [json.dumps(payload, ensure_ascii=False)]
    subject = _prompt_section(chunks[0], "subject_definitions") if chunks else ""
    lines = []
    for chunk in chunks:
        detail = _prompt_section(chunk, "detailed_description")
        if detail:
            lines.append(detail)
    return {"subject": subject, "chunks": lines, "missing": not subject and not lines}


def causal_ode_cases(versions: list[dict]) -> list[dict]:
    order: list[str] = []
    seen: set[str] = set()
    if CAUSAL_ODE_BENCH.is_dir():
        for path in sorted(CAUSAL_ODE_BENCH.glob("*.json")):
            order.append(path.stem)
            seen.add(path.stem)
    for version in versions:
        found = version["root"].glob("*.mp4") if version.get("layout") == "flat" else version["root"].glob("*/output_ode.mp4")
        for video in sorted(found):
            case_id = video.stem if version.get("layout") == "flat" else video.parent.name
            if case_id not in seen and CASE_ID.fullmatch(case_id):
                order.append(case_id)
                seen.add(case_id)
    rows = []
    for case_id in order:
        videos = []
        ready = False
        for version in versions:
            video = _video_file(version, case_id)
            exists = video.is_file()
            ready = ready or exists
            rev = ""
            if exists:
                try:
                    rev = causal_faststart.revision(video)
                except OSError:
                    rev = ""
            videos.append({"id": version["id"], "label": version["label"], "ready": exists, "rev": rev})
        if not ready:
            continue
        image = _reference_image(case_id)
        rows.append({
            "id": case_id,
            "videos": videos,
            "image": image is not None,
            "prompt": _case_prompt(case_id),
        })
    return rows


def _version_by_id(version_id: str) -> dict:
    if not CASE_ID.fullmatch(version_id):
        abort(404)
    for version in causal_ode_versions():
        if version["id"] == version_id:
            return version
    abort(404)


def _arpika6_prompt(case_id: str) -> dict:
    path = ARPIKA6_CASES / f"{case_id}.json"
    if not path.is_file():
        return {"missing": True, "scene": "", "soundscape": "", "music": "", "chunks": []}
    try:
        captions = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"missing": True, "scene": "", "soundscape": "", "music": "", "chunks": []}
    if not isinstance(captions, list) or not captions or not isinstance(captions[0], str):
        return {"missing": True, "scene": "", "soundscape": "", "music": "", "chunks": []}
    first = captions[0]
    scene = first.split("\n\ndetailed_description:\n", 1)[0].strip()
    soundscape = ""
    music = ""
    if "\noverall_soundscape:\n" in first:
        soundscape = first.split("\noverall_soundscape:\n", 1)[1].split("\n\nnon_diegetic_music:\n", 1)[0].strip()
    if "\nnon_diegetic_music:\n" in first:
        music = first.split("\nnon_diegetic_music:\n", 1)[1].strip()
    chunks = []
    for caption in captions:
        if not isinstance(caption, str) or "\ndetailed_description:\n" not in caption:
            continue
        detail = caption.split("\ndetailed_description:\n", 1)[1].split("\n\noverall_soundscape:\n", 1)[0].strip()
        if soundscape and detail.endswith(soundscape):
            detail = detail[: -len(soundscape)].removesuffix(" At the same time,").strip()
        chunks.append(detail)
    return {"missing": False, "scene": scene, "soundscape": soundscape, "music": music, "chunks": chunks}


def arpika6_cases() -> list[dict]:
    if not ARPIKA6_OUTPUT.is_dir():
        return []
    rows = []
    for video in sorted(ARPIKA6_OUTPUT.glob("*.mp4")):
        case_id = video.stem
        if not CASE_ID.fullmatch(case_id) or not video.is_file() or video.stat().st_size <= 0:
            continue
        image = ARPIKA6_IMAGES / f"{case_id}.jpg"
        rows.append({
            "id": case_id,
            "rev": int(video.stat().st_mtime),
            "image": image.is_file(),
            "prompt": _arpika6_prompt(case_id),
        })
    return rows


def status_for(project: dict) -> dict:
    if project.get("local"):
        if project["slug"] == "h3-480-quality":
            ready = (H3_480_QUALITY / "side_by_side.mp4").is_file()
        elif project["slug"] == "causal-ode":
            ready = bool(causal_ode_versions())
        elif project["slug"] == "causalcd-pika":
            ready = any(v["id"] == CAUSALCD_PIKA_BASELINE for v in causal_ode_versions())
        elif project["slug"] == "arpika6":
            ready = ARPIKA6_OUTPUT.is_dir() and any(ARPIKA6_OUTPUT.glob("*.mp4"))
        else:
            ready = (WAN_COMPARE / "index.html").is_file()
        return {"up": ready, "detail": "local" if ready else "missing"}
    try:
        response = SESSION.get(f"http://127.0.0.1:{project['port']}{project['health']}", timeout=2.0)
        return {"up": response.ok, "detail": f"HTTP {response.status_code}"}
    except requests.RequestException as exc:
        return {"up": False, "detail": str(exc)}


H3_480_QUALITY = checkpoint_sync.TEMP_MIRROR / "h3_480_quality"


@app.get("/h3-480-quality")
@app.get("/h3-480-quality/")
def h3_480_quality_page():
    return render_template("h3_480_quality.html",
                           ready=(H3_480_QUALITY / "side_by_side.mp4").is_file(),
                           fp8_ready=(H3_480_FP8 / "side_by_side.mp4").is_file(),
                           streamrender_ready=(H3_STREAMRENDER / "side_by_side.mp4").is_file(),
                           query_backend_ready=(H3_QUERY_BACKEND / "side_by_side.mp4").is_file(),
                           fa3_ready=(H3_FA3_AB / "cudnn_left_fa3_right.mp4").is_file())


@app.get("/h3-480-quality/media")
def h3_480_quality_media():
    return send_from_directory(H3_480_QUALITY, "side_by_side.mp4", conditional=True)


H3_480_FP8 = checkpoint_sync.TEMP_MIRROR / "h3_480_fp8"


@app.get("/h3-480-quality/fp8-media")
def h3_480_fp8_media():
    return send_from_directory(H3_480_FP8, "side_by_side.mp4", conditional=True)


H3_STREAMRENDER = checkpoint_sync.TEMP_MIRROR / "h3_streamrender"


@app.get("/h3-480-quality/streamrender-media")
def h3_streamrender_media():
    return send_from_directory(H3_STREAMRENDER, "side_by_side.mp4", conditional=True)


H3_QUERY_BACKEND = checkpoint_sync.TEMP_MIRROR / "h3_768_query_backend"


@app.get("/h3-480-quality/query-backend-media")
def h3_query_backend_media():
    return send_from_directory(H3_QUERY_BACKEND, "side_by_side.mp4", conditional=True)


H3_FA3_AB = checkpoint_sync.TEMP_MIRROR / "h3_768_fa3_full_ab"


@app.get("/h3-480-quality/fa3-media")
def h3_fa3_media():
    return send_from_directory(H3_FA3_AB, "cudnn_left_fa3_right.mp4", conditional=True)


@app.get("/")
def home():
    projects = [{**project, "status": status_for(project)} for project in PROJECTS]
    return render_template("home.html", projects=projects, port=PORT)


@app.get("/api/health")
def health():
    return jsonify(status="ok", app=APP_ID, pid=os.getpid(), projects=len(PROJECTS))


@app.get("/api/projects")
def projects_api():
    return jsonify([{**project, "status": status_for(project)} for project in PROJECTS])


@app.get("/wan-compare")
def wan_compare_root():
    return redirect("/wan-compare/", code=308)


@app.get("/wan-compare/")
@app.get("/wan-compare/<path:filename>")
def wan_compare(filename: str = "index.html"):
    root = WAN_COMPARE.resolve()
    if not root.is_dir():
        abort(404)
    target = (root / filename).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        abort(404)
    if target.is_dir():
        target = target / "index.html"
    if not target.is_file():
        abort(404)
    return send_from_directory(root, target.relative_to(root).as_posix(), conditional=True)


@app.get("/causal-ode")
def causal_ode_root():
    return redirect("/causal-ode/", code=308)


@app.get("/causal-ode/")
def causal_ode_page():
    versions = [version for version in causal_ode_versions() if version["id"] not in CAUSALCD_PIKA_EMA]
    return render_template(
        "causal_ode.html",
        versions=versions,
        cases=causal_ode_cases(versions),
    )


@app.get("/causalcd-pika/")
def causalcd_pika_page():
    available = {version["id"]: version for version in causal_ode_versions()}
    names = (CAUSALCD_PIKA_BASELINE, *CAUSALCD_PIKA_EMA, "causalode_5000_fixt")
    versions = [available[name] for name in names if name in available]
    return render_template(
        "causal_ode.html",
        versions=versions,
        cases=causal_ode_cases(versions),
        pika_compare=True,
    )


@app.get("/causal-ode/media/<version_id>/<case_id>")
def causal_ode_media(version_id: str, case_id: str):
    if not CASE_ID.fullmatch(case_id):
        abort(404)
    version = _version_by_id(version_id)
    video = _video_file(version, case_id).resolve()
    try:
        video.relative_to(version["root"].resolve())
    except ValueError:
        abort(404)
    if not video.is_file():
        abort(404)
    cached = causal_faststart.ready_copy(version_id, case_id, video)
    served = cached or video
    response = send_from_directory(served.parent, served.name, conditional=True, mimetype="video/mp4")
    response.headers["Accept-Ranges"] = "bytes"
    response.headers["Cache-Control"] = "public, max-age=3600"
    return response


@app.get("/arpika6")
def arpika6_root():
    return redirect("/arpika6/", code=308)


@app.get("/arpika6/")
def arpika6_page():
    cases = arpika6_cases()
    return render_template("arpika6.html", cases=cases)


@app.get("/arpika6/media/<case_id>")
def arpika6_media(case_id: str):
    if not CASE_ID.fullmatch(case_id):
        abort(404)
    video = (ARPIKA6_OUTPUT / f"{case_id}.mp4").resolve()
    try:
        video.relative_to(ARPIKA6_OUTPUT.resolve())
    except ValueError:
        abort(404)
    if not video.is_file():
        abort(404)
    response = send_from_directory(video.parent, video.name, conditional=True, mimetype="video/mp4")
    response.headers["Accept-Ranges"] = "bytes"
    response.headers["Cache-Control"] = "public, max-age=3600"
    return response


@app.get("/arpika6/image/<case_id>")
def arpika6_image(case_id: str):
    if not CASE_ID.fullmatch(case_id):
        abort(404)
    image = (ARPIKA6_IMAGES / f"{case_id}.jpg").resolve()
    try:
        image.relative_to(ARPIKA6_IMAGES.resolve())
    except ValueError:
        abort(404)
    if not image.is_file():
        abort(404)
    return send_from_directory(image.parent, image.name, conditional=True)


@app.get("/causal-ode/image/<case_id>")
def causal_ode_image(case_id: str):
    if not CASE_ID.fullmatch(case_id):
        abort(404)
    image = _reference_image(case_id)
    if image is None:
        abort(404)
    return send_from_directory(image.parent, image.name, conditional=True)


def make_proxy_route(slug: str) -> None:
    project = BY_SLUG[slug]
    if project.get("local"):
        return

    def handler(path: str = ""):
        return proxy(project, path)

    handler.__name__ = f"proxy_{slug.replace('-', '_')}"
    methods = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
    app.add_url_rule(project["mount"], handler.__name__ + "_root", handler, defaults={"path": ""}, methods=methods)

    def slash_handler():
        return proxy(project, "/")

    slash_handler.__name__ = handler.__name__ + "_slash"
    app.add_url_rule(project["mount"] + "/", slash_handler.__name__, slash_handler, methods=methods)
    app.add_url_rule(project["mount"] + "/<path:path>", handler.__name__, handler, methods=methods)


for _slug in BY_SLUG:
    make_proxy_route(_slug)


if __name__ == "__main__":
    causal_faststart.start()
    checkpoint_sync.start()
    app.run(host=HOST, port=PORT, threaded=True, debug=False)
