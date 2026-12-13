#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EquinoxAI - Tam Kapsamlı Proje & AI Debug/Log Sistemi
Hiçbir proje dosyasını değiştirmez. Sadece okur, analiz eder ve çalışma zamanını loglar.
Kullanım:
    python debug.py
    python debug.py main.py [argümanlar...]
"""
import ast
import datetime
import functools
import hashlib
import inspect
import json
import logging
import os
import runpy
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
# ==============================================================================
# AYARLAR
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "debug_logs"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = LOG_DIR / f"full_debug_{TIMESTAMP}.log"
JSON_REPORT_FILE = LOG_DIR / f"full_report_{TIMESTAMP}.json"
IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
    ".idea", ".vscode", "debug_logs", "dist", "build", ".mypy_cache", ".pytest_cache"
}
KNOWLEDGE_EXTENSIONS = {".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".tsv", ".xml"}
KNOWLEDGE_DIR_HINTS = {"bilgi", "info", "knowledge", "data", "docs", "prompts", "context", "rag"}
MAX_KNOWLEDGE_PREVIEW_CHARS = 3000  # Bilgi dosyası önizleme limiti
MAX_ARG_REPR_LEN = 300              # Loglarda argüman/dönüş değeri uzunluk limiti
# ==============================================================================
# LOGGER KURULUMU
# ==============================================================================
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("EquinoxDebugger")
logger.setLevel(logging.DEBUG)
logger.handlers.clear()
file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter(
    "[%(asctime)s.%(msecs)03d] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
file_handler.setFormatter(file_formatter)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter("[DEBUG] %(message)s")
console_handler.setFormatter(console_formatter)
logger.addHandler(file_handler)
logger.addHandler(console_handler)
# Çalışma zamanı istatistikleri
REPORT: Dict[str, Any] = {
    "timestamp": TIMESTAMP,
    "project_root": str(PROJECT_ROOT),
    "files": [],
    "knowledge_files": [],
    "ast_analysis": [],
    "files_opened_at_runtime": [],
    "knowledge_files_never_opened": [],
    "ai_calls": [],
    "exceptions": [],
    "function_call_count": 0,
}
OPENED_FILES_SET: Set[str] = set()
def safe_repr(obj: Any, max_len: int = MAX_ARG_REPR_LEN) -> str:
    try:
        r = repr(obj)
    except Exception as e:
        r = f"<repr-error: {e}>"
    if len(r) > max_len:
        return r[:max_len] + f"... [+{len(r) - max_len} chars]"
    return r
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except Exception:
        return "ERROR"
# ==============================================================================
# 1. PROJE TARAMA & BİLGİ DOSYALARI ANALİZİ
# ==============================================================================
def scan_project() -> None:
    logger.info("=" * 70)
    logger.info("FAZ 1: PROJE DOSYA ENVANTERİ VE BİLGİ DOSYALARI TARANIYOR")
    logger.info(f"Proje Dizini: {PROJECT_ROOT}")
    logger.info("=" * 70)
    all_files: List[Path] = []
    for root, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for fname in sorted(files):
            fpath = Path(root) / fname
            if fpath == Path(__file__).resolve():
                continue
            all_files.append(fpath)
    for fpath in all_files:
        rel = fpath.relative_to(PROJECT_ROOT)
        try:
            size = fpath.stat().st_size
        except Exception:
            size = -1
        file_info = {
            "path": str(rel),
            "size_bytes": size,
            "ext": fpath.suffix.lower(),
            "sha256_short": sha256_file(fpath),
        }
        REPORT["files"].append(file_info)
        logger.debug(f"DOSYA: {rel} | {size} bytes | sha256:{file_info['sha256_short']}")
        # Bilgi / veri dosyası mı kontrol et
        parts_lower = {p.lower() for p in rel.parts}
        is_knowledge = (
            fpath.suffix.lower() in KNOWLEDGE_EXTENSIONS
            or bool(parts_lower & KNOWLEDGE_DIR_HINTS)
        )
        if is_knowledge:
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace")
                lines = content.splitlines()
                preview = content[:MAX_KNOWLEDGE_PREVIEW_CHARS]
                if len(content) > MAX_KNOWLEDGE_PREVIEW_CHARS:
                    preview += f"\n... [TOPLAM {len(content)} KARAKTER, {len(lines)} SATIR]"
                k_info = {
                    "path": str(rel),
                    "chars": len(content),
                    "lines": len(lines),
                    "preview": preview,
                }
                REPORT["knowledge_files"].append(k_info)
                logger.info(f"BİLGİ DOSYASI BULUNDU: {rel} ({len(lines)} satır, {len(content)} karakter)")
                logger.debug(f"--- BİLGİ DOSYASI İÇERİĞİ [{rel}] ---\n{preview}\n--- SON [{rel}] ---")
            except Exception as e:
                logger.warning(f"Bilgi dosyası okunamadı [{rel}]: {e}")
    logger.info(f"Toplam {len(REPORT['files'])} dosya, {len(REPORT['knowledge_files'])} bilgi dosyası tarandı.")
# ==============================================================================
# 2. STATİK PYTHON KOD ANALİZİ (AST)
# ==============================================================================
def analyze_python_files() -> None:
    logger.info("=" * 70)
    logger.info("FAZ 2: PYTHON KODLARI STATİK ANALİZİ (AST)")
    logger.info("=" * 70)
    for f_info in REPORT["files"]:
        if f_info["ext"] != ".py":
            continue
        fpath = PROJECT_ROOT / f_info["path"]
        try:
            source = fpath.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=str(fpath))
            imports = []
            classes = []
            functions = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for alias in node.names:
                        imports.append(f"{mod}.{alias.name}")
                elif isinstance(node, ast.ClassDef):
                    classes.append(node.name)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(node.name)
            ast_info = {
                "file": f_info["path"],
                "lines": len(source.splitlines()),
                "imports": sorted(set(imports)),
                "classes": classes,
                "functions": functions,
                "syntax_ok": True,
            }
            REPORT["ast_analysis"].append(ast_info)
            logger.debug(
                f"AST [{f_info['path']}]: {len(classes)} sınıf, {len(functions)} fonksiyon, "
                f"importlar={ast_info['imports']}"
            )
        except SyntaxError as se:
            err = f"SYNTAX HATASI [{f_info['path']}:{se.lineno}]: {se.msg}"
            logger.error(err)
            REPORT["ast_analysis"].append({
                "file": f_info["path"],
                "syntax_ok": False,
                "error": err,
            })
        except Exception as e:
            logger.error(f"AST analiz hatası [{f_info['path']}]: {e}")
# ==============================================================================
# 3. ÇALIŞMA ZAMANI HOOK'LARI (DOSYA OKUMA + AI ÇAĞRILARI + TRACE)
# ==============================================================================
def install_file_open_hook() -> None:
    """Projenin çalışma sırasında hangi dosyaları (özellikle bilgi dosyalarını) açtığını loglar."""
    import builtins
    orig_open = builtins.open
    @functools.wraps(orig_open)
    def hooked_open(file, mode="r", *args, **kwargs):
        try:
            fpath = Path(file).resolve()
            if PROJECT_ROOT in fpath.parents or fpath == PROJECT_ROOT:
                rel = str(fpath.relative_to(PROJECT_ROOT))
                if not rel.startswith("debug_logs"):
                    OPENED_FILES_SET.add(rel)
                    if rel not in REPORT["files_opened_at_runtime"]:
                        REPORT["files_opened_at_runtime"].append(rel)
                    logger.debug(f"[FILE_IO] open('{rel}', mode='{mode}')")
        except Exception:
            pass
        return orig_open(file, mode, *args, **kwargs)
    builtins.open = hooked_open
def install_ai_hooks() -> None:
    """Yaygın AI SDK'ları ve HTTP istemcilerini bellek içinde sarmalayarak prompt/yanıt loglar."""
    # 1) requests hook
    try:
        import requests
        orig_request = requests.Session.request
        @functools.wraps(orig_request)
        def hooked_request(self, method, url, *args, **kwargs):
            t0 = time.perf_counter()
            payload = kwargs.get("json") or kwargs.get("data")
            logger.debug(f"[HTTP_REQ] {method} {url} | payload={safe_repr(payload, 800)}")
            try:
                resp = orig_request(self, method, url, *args, **kwargs)
                dt = round((time.perf_counter() - t0) * 1000, 1)
                logger.debug(f"[HTTP_RESP] {resp.status_code} ({dt}ms) {url} | body={safe_repr(resp.text, 800)}")
                REPORT["ai_calls"].append({
                    "type": "http",
                    "method": method,
                    "url": str(url),
                    "status": resp.status_code,
                    "ms": dt,
                    "request_preview": safe_repr(payload, 400),
                    "response_preview": safe_repr(resp.text, 400),
                })
                return resp
            except Exception as e:
                logger.error(f"[HTTP_ERR] {method} {url} -> {e}")
                raise
        requests.Session.request = hooked_request
        logger.debug("Hook aktif: requests.Session.request")
    except ImportError:
        pass
    # 2) openai hook (v1+)
    try:
        import openai
        if hasattr(openai, "resources") and hasattr(openai.resources, "chat"):
            from openai.resources.chat.completions import Completions
            orig_create = Completions.create
            @functools.wraps(orig_create)
            def hooked_openai_create(self, *args, **kwargs):
                t0 = time.perf_counter()
                model = kwargs.get("model", "unknown")
                messages = kwargs.get("messages", [])
                logger.info(f"[AI_CALL:OpenAI] model={model} | mesaj_sayısı={len(messages)}")
                logger.debug(f"[AI_PROMPT:OpenAI] {safe_repr(messages, 1500)}")
                resp = orig_create(self, *args, **kwargs)
                dt = round((time.perf_counter() - t0) * 1000, 1)
                logger.debug(f"[AI_RESP:OpenAI] ({dt}ms) {safe_repr(resp, 1500)}")
                REPORT["ai_calls"].append({
                    "type": "openai",
                    "model": model,
                    "ms": dt,
                    "messages_count": len(messages),
                    "prompt_preview": safe_repr(messages, 500),
                    "response_preview": safe_repr(resp, 500),
                })
                return resp
            Completions.create = hooked_openai_create
            logger.debug("Hook aktif: openai.Completions.create")
    except Exception:
        pass
def make_tracer():
    """Sadece proje içindeki .py dosyalarının çağrı/dönüş/hata izini sürer."""
    root_str = str(PROJECT_ROOT).lower()
    self_file = str(Path(__file__).resolve()).lower()
    def tracer(frame, event, arg):
        filename = frame.f_code.co_filename
        fname_lower = filename.lower()
        # Sadece proje içindeki dosyaları izle (debug.py ve stdlib hariç)
        if not fname_lower.startswith(root_str) or fname_lower == self_file:
            return None
        if "debug_logs" in fname_lower or "venv" in fname_lower:
            return None
        rel_file = os.path.relpath(filename, PROJECT_ROOT)
        func_name = frame.f_code.co_name
        lineno = frame.f_lineno
        if event == "call":
            REPORT["function_call_count"] += 1
            try:
                args_info = inspect.getargvalues(frame)
                locals_preview = {
                    k: safe_repr(args_info.locals[k], 120)
                    for k in args_info.args
                    if k in args_info.locals
                }
            except Exception:
                locals_preview = {}
            logger.debug(f"[CALL] {rel_file}:{lineno} -> {func_name}({locals_preview})")
            return tracer
        elif event == "return":
            logger.debug(f"[RET]  {rel_file}:{lineno} <- {func_name} = {safe_repr(arg, 200)}")
        elif event == "exception":
            exc_type, exc_val, _ = arg
            err_msg = f"[EXC]  {rel_file}:{lineno} in {func_name}: {exc_type.__name__}: {exc_val}"
            logger.error(err_msg)
            REPORT["exceptions"].append(err_msg)
        return tracer
    return tracer
# ==============================================================================
# 4. GİRİŞ NOKTASI BULMA VE ÇALIŞTIRMA
# ==============================================================================
def find_entry_point() -> Optional[Path]:
    if len(sys.argv) > 1:
        candidate = PROJECT_ROOT / sys.argv[1]
        if candidate.exists():
            return candidate
        logger.error(f"Belirtilen giriş dosyası bulunamadı: {candidate}")
        return None
    for name in ("main.py", "app.py", "run.py", "bot.py", "start.py", "index.py", "equinox.py"):
        candidate = PROJECT_ROOT / name
        if candidate.exists():
            return candidate
    return None
def finalize_report() -> None:
    # Hangi bilgi dosyaları hiç açılmadı?
    for k in REPORT["knowledge_files"]:
        if k["path"] not in OPENED_FILES_SET:
            REPORT["knowledge_files_never_opened"].append(k["path"])
    logger.info("=" * 70)
    logger.info("ÖZET RAPOR")
    logger.info(f"Toplam Fonksiyon Çağrısı : {REPORT['function_call_count']}")
    logger.info(f"Toplam AI/HTTP Çağrısı   : {len(REPORT['ai_calls'])}")
    logger.info(f"Toplam Hata (Exception)  : {len(REPORT['exceptions'])}")
    logger.info(f"Açılan Proje Dosyaları   : {len(REPORT['files_opened_at_runtime'])}")
    logger.info(f"HİÇ AÇILMAYAN Bilgi Dosyaları ({len(REPORT['knowledge_files_never_opened'])}): "
                f"{REPORT['knowledge_files_never_opened']}")
    logger.info(f"Detaylı Log Dosyası      : {LOG_FILE}")
    logger.info(f"JSON Rapor Dosyası       : {JSON_REPORT_FILE}")
    logger.info("=" * 70)
    with open(JSON_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(REPORT, f, ensure_ascii=False, indent=2)
def main() -> None:
    t_start = time.perf_counter()
    scan_project()
    analyze_python_files()
    entry = find_entry_point()
    if not entry:
        logger.warning("Çalıştırılacak giriş dosyası (main.py, app.py vb.) bulunamadı. Sadece statik analiz tamamlandı.")
        finalize_report()
        return
    logger.info("=" * 70)
    logger.info(f"FAZ 3: ÇALIŞMA ZAMANI İZLEME BAŞLIYOR -> {entry.name}")
    logger.info("=" * 70)
    install_file_open_hook()
    install_ai_hooks()
    # sys.argv'yi hedef script'e göre ayarla
    sys.argv = [str(entry)] + sys.argv[2:]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    tracer = make_tracer()
    sys.settrace(tracer)
    try:
        runpy.run_path(str(entry), run_name="__main__")
    except SystemExit as se:
        logger.info(f"Program SystemExit ile sonlandı (kod={se.code})")
    except Exception:
        tb = traceback.format_exc()
        logger.critical(f"KRİTİK ÇÖKME:\n{tb}")
        REPORT["exceptions"].append(tb)
    finally:
        sys.settrace(None)
        elapsed = round(time.perf_counter() - t_start, 2)
        logger.info(f"Çalışma süresi: {elapsed}s")
        finalize_report()
if __name__ == "__main__":
    main()