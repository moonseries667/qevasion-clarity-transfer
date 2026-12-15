import time
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from src.utils import get_logger, resolve_project_path

QEVASION_CANONICAL_LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
QNLI_CANONICAL_LABELS = ["entailment", "not_entailment"]

_QEVASION_ALIAS_MAP = {
    "clear reply": 0,
    "clear_reply": 0,
    "0": 0,
    "ambivalent": 1,
    "ambivalent reply": 1,
    "ambivalent_reply": 1,
    "1": 1,
    "clear non-reply": 2,
    "clear non reply": 2,
    "clear_non_reply": 2,
    "non-reply": 2,
    "2": 2,
}


def _safe_str(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _detect_col(columns: List[str], candidates: List[str]) -> Optional[str]:
    col_lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in col_lower:
            return col_lower[cand.lower()]
    return None


def _normalize_qevasion_label(raw_val: Any, raw_mapping: Dict[str, int]) -> int:
    key = _safe_str(raw_val).lower()
    if key in _QEVASION_ALIAS_MAP:
        idx = _QEVASION_ALIAS_MAP[key]
        raw_mapping[_safe_str(raw_val)] = idx
        return idx
    raise ValueError(f"Unrecognized QEvasion clarity_label: {raw_val!r}")


def _convert_qevasion_split(
    split_ds: Any,
    split_name: str,
    raw_mapping: Dict[str, int],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    cols = list(split_ds.column_names)
    q_col = _detect_col(cols, ["question", "interview_question", "text_a"])
    a_col = _detect_col(cols, ["interview_answer", "answer", "text_b"])
    y_col = _detect_col(cols, ["clarity_label", "label"])
    ev_col = _detect_col(cols, ["evasion_label"])
    title_col = _detect_col(cols, ["title"])
    pres_col = _detect_col(cols, ["president"])
    date_col = _detect_col(cols, ["date"])

    if not q_col or not a_col or not y_col:
        raise KeyError(f"Missing required columns in QEvasion {split_name}: {cols}")

    records: List[Dict[str, Any]] = []
    missing_q = 0
    missing_a = 0
    missing_y = 0

    for idx, row in enumerate(split_ds):
        q = _safe_str(row.get(q_col))
        a = _safe_str(row.get(a_col))
        raw_y = row.get(y_col)
        if not q:
            missing_q += 1
        if not a:
            missing_a += 1
        if raw_y is None or _safe_str(raw_y) == "":
            missing_y += 1
            continue
        label = _normalize_qevasion_label(raw_y, raw_mapping)
        title = _safe_str(row.get(title_col)) if title_col else ""
        president = _safe_str(row.get(pres_col)) if pres_col else ""
        group = title or president or f"{split_name}_{idx}"
        records.append(
            {
                "sample_id": f"qev_{split_name}_{idx}",
                "text_a": q,
                "text_b": a,
                "label": label,
                "group": group,
                "title": title,
                "president": president,
                "date": _safe_str(row.get(date_col)) if date_col else "",
                "evasion_label": _safe_str(row.get(ev_col)) if ev_col else "",
            }
        )

    stats = {
        "raw_rows": len(split_ds),
        "usable_rows": len(records),
        "missing_question": missing_q,
        "missing_answer": missing_a,
        "missing_label": missing_y,
    }
    return records, stats


def load_qevasion_data(cfg: Dict[str, Any]) -> Dict[str, Any]:
    logger = get_logger("adapters.qevasion")
    qcfg = cfg["qevasion"]
    seed = int(cfg.get("seed", 42))
    cache_dir = str(resolve_project_path(cfg["paths"]["cache_dir"]))
    dataset_name = qcfg["dataset_name"]

    t0 = time.time()
    logger.info("Loading dataset %s (cache=%s)...", dataset_name, cache_dir)
    ds = load_dataset(dataset_name, cache_dir=cache_dir)
    logger.info("Loaded %s in %.2fs. Splits: %s", dataset_name, time.time() - t0, list(ds.keys()))

    raw_mapping: Dict[str, int] = {}
    train_records, train_raw_stats = _convert_qevasion_split(ds["train"], "train", raw_mapping)

    has_labeled_test = "test" in ds and len(ds["test"]) > 0
    test_records: List[Dict[str, Any]] = []
    test_raw_stats: Dict[str, int] = {}
    if has_labeled_test:
        try:
            test_records, test_raw_stats = _convert_qevasion_split(ds["test"], "test", raw_mapping)
            if not test_records:
                has_labeled_test = False
        except Exception as exc:
            logger.warning("Official QEvasion test split unusable (%s); falling back to grouped holdout.", exc)
            has_labeled_test = False

    if not has_labeled_test:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        groups_all = [r["group"] for r in train_records]
        tr_idx, te_idx = next(gss_test.split(train_records, [r["label"] for r in train_records], groups_all))
        test_records = [train_records[i] for i in te_idx]
        train_records = [train_records[i] for i in tr_idx]
        test_raw_stats = {"raw_rows": len(test_records), "usable_rows": len(test_records), "missing_question": 0, "missing_answer": 0, "missing_label": 0}

    val_ratio = float(qcfg.get("val_ratio", 0.15))
    groups = [r["group"] for r in train_records]
    labels = [r["label"] for r in train_records]
    unique_groups = len(set(groups))
    if unique_groups >= 5:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        tr_idx, val_idx = next(gss.split(train_records, labels, groups))
        split_method = "GroupShuffleSplit(group)"
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        tr_idx, val_idx = next(sss.split(train_records, labels))
        split_method = "StratifiedShuffleSplit(fallback)"

    tr_split = [train_records[i] for i in tr_idx]
    val_split = [train_records[i] for i in val_idx]

    train_titles = {r["title"] for r in tr_split + val_split if r["title"]}
    test_titles = {r["title"] for r in test_records if r["title"]}
    train_pres = {r["president"] for r in tr_split + val_split if r["president"]}
    test_pres = {r["president"] for r in test_records if r["president"]}

    meta = {
        "dataset_name": dataset_name,
        "columns_train": list(ds["train"].column_names),
        "raw_label_mapping": raw_mapping,
        "canonical_labels": QEVASION_CANONICAL_LABELS,
        "val_split_method": split_method,
        "official_test_used": has_labeled_test,
        "raw_stats": {"train_full": train_raw_stats, "test": test_raw_stats},
        "source_overlap": {
            "train_unique_titles": len(train_titles),
            "test_unique_titles": len(test_titles),
            "shared_titles": len(train_titles & test_titles),
            "train_unique_presidents": len(train_pres),
            "test_unique_presidents": len(test_pres),
            "shared_presidents": sorted(train_pres & test_pres),
        },
    }
    logger.info(
        "QEvasion ready: train=%d, val=%d, test=%d (%s, shared_titles=%d)",
        len(tr_split), len(val_split), len(test_records), split_method, len(train_titles & test_titles),
    )
    return {
        "train": tr_split,
        "val": val_split,
        "test": test_records,
        "label_names": QEVASION_CANONICAL_LABELS,
        "meta": meta,
    }


def load_qnli_data(cfg: Dict[str, Any], pool_size_override: Optional[int] = None) -> Dict[str, Any]:
    logger = get_logger("adapters.qnli")
    ncfg = cfg["qnli"]
    seed = int(cfg.get("seed", 42))
    cache_dir = str(resolve_project_path(cfg["paths"]["cache_dir"]))

    t0 = time.time()
    try:
        logger.info("Loading QNLI from %s/%s...", ncfg["dataset_name"], ncfg["subset"])
        ds = load_dataset(ncfg["dataset_name"], ncfg["subset"], cache_dir=cache_dir)
    except Exception as exc:
        logger.warning("Primary QNLI load failed (%s); falling back to %s", exc, ncfg["fallback_dataset"])
        ds = load_dataset(ncfg["fallback_dataset"], ncfg["subset"], cache_dir=cache_dir)
    logger.info("Loaded QNLI in %.2fs. Raw train=%d, validation=%d", time.time() - t0, len(ds["train"]), len(ds["validation"]))

    def _to_records(split_ds: Any, split_name: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx, row in enumerate(split_ds):
            lbl = int(row["label"])
            if lbl not in (0, 1):
                continue
            out.append(
                {
                    "sample_id": f"qnli_{split_name}_{idx}",
                    "text_a": _safe_str(row["question"]),
                    "text_b": _safe_str(row["sentence"]),
                    "label": lbl,
                    "group": "qnli",
                }
            )
        return out

    full_train = _to_records(ds["train"], "train")
    test_records = _to_records(ds["validation"], "validation")

    val_size = min(int(ncfg.get("val_size", 2000)), len(full_train) // 5)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    rem_idx, val_idx = next(sss_val.split(full_train, [r["label"] for r in full_train]))
    val_records = [full_train[i] for i in val_idx]
    rem_records = [full_train[i] for i in rem_idx]

    pool_size = int(pool_size_override if pool_size_override is not None else ncfg.get("train_pool_size", 20000))
    if pool_size > 0 and pool_size < len(rem_records):
        sss_pool = StratifiedShuffleSplit(n_splits=1, train_size=pool_size, random_state=seed)
        pool_idx, _ = next(sss_pool.split(rem_records, [r["label"] for r in rem_records]))
        train_pool = [rem_records[i] for i in pool_idx]
    else:
        train_pool = rem_records

    meta = {
        "dataset_name": f"{ncfg['dataset_name']}/{ncfg['subset']}",
        "canonical_labels": QNLI_CANONICAL_LABELS,
        "raw_train_total": len(full_train),
        "controlled_train_pool_size": len(train_pool),
        "val_size": len(val_records),
        "test_size": len(test_records),
        "test_source": "official_validation_split",
    }
    logger.info(
        "QNLI ready: train_pool=%d (raw=%d), val=%d, test=%d",
        len(train_pool), len(full_train), len(val_records), len(test_records),
    )
    return {
        "train": train_pool,
        "val": val_records,
        "test": test_records,
        "label_names": QNLI_CANONICAL_LABELS,
        "meta": meta,
    }


def stratified_subset(records: List[Dict[str, Any]], ratio: float, seed: int = 42) -> List[Dict[str, Any]]:
    if ratio >= 0.999:
        return list(records)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=ratio, random_state=seed)
    idx, _ = next(sss.split(records, [r["label"] for r in records]))
    return [records[i] for i in idx]
