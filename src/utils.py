import os

if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import csv
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_project_path(rel_path: str | Path) -> Path:
    path = Path(rel_path)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def load_config(config_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    path = resolve_project_path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_project_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    dirs: Dict[str, Path] = {}
    for key, rel in cfg.get("paths", {}).items():
        p = resolve_project_path(rel)
        p.mkdir(parents=True, exist_ok=True)
        dirs[key] = p
    return dirs


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device_and_batch_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    tcfg = cfg.get("transformer", {})
    if torch.cuda.is_available():
        device = torch.device("cuda")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        use_bf16 = torch.cuda.is_bf16_supported()
        use_fp16 = not use_bf16
        if vram_gb >= 10.0:
            batch_size = int(tcfg.get("batch_size_gpu_high", 16))
        else:
            batch_size = int(tcfg.get("batch_size_gpu_mid", 8))
        target_eff = int(tcfg.get("grad_accum_target_effective", 16))
        grad_accum = max(1, target_eff // batch_size)
        return {
            "device": device,
            "device_name": torch.cuda.get_device_name(0),
            "vram_gb": round(vram_gb, 2),
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "fp16": use_fp16,
            "bf16": use_bf16,
        }
    batch_size = int(tcfg.get("batch_size_cpu", 4))
    return {
        "device": torch.device("cpu"),
        "device_name": "CPU",
        "vram_gb": 0.0,
        "batch_size": batch_size,
        "grad_accum": max(1, int(tcfg.get("grad_accum_target_effective", 16)) // batch_size),
        "fp16": False,
        "bf16": False,
    }


def configure_cjk_font() -> str:
    candidates = [
        "SimHei",
        "Microsoft YaHei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = "DejaVu Sans"
    for name in candidates:
        if name in available:
            chosen = name
            break
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def save_json(data: Any, path: str | Path) -> Path:
    p = resolve_project_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return p


def load_json(path: str | Path) -> Any:
    p = resolve_project_path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows: Sequence[Dict[str, Any]], path: str | Path, fieldnames: Optional[List[str]] = None) -> Path:
    p = resolve_project_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return p
    cols = fieldnames or list(rows[0].keys())
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return p


def compute_classification_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    label_names: Sequence[str],
) -> Dict[str, Any]:
    y_t = np.asarray(list(y_true), dtype=int)
    y_p = np.asarray(list(y_pred), dtype=int)
    labels = list(range(len(label_names)))
    acc = float(accuracy_score(y_t, y_p))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_t, y_p, labels=labels, average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_t, y_p, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_t, y_p, labels=labels)
    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(label_names):
        per_class[name] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_class_weights(labels: Sequence[int], num_classes: int, power: float = 0.5) -> np.ndarray:
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = (counts.sum() / (num_classes * counts)) ** power
    return (raw / raw.mean()).astype(np.float32)
