from collections import Counter
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from src.utils import (
    compute_classification_metrics,
    get_logger,
    save_csv,
    save_json,
)


def _format_pair(records: List[Dict[str, Any]]) -> List[str]:
    return [f"Question: {r['text_a']} [SEP] Answer: {r['text_b']}" for r in records]


def run_majority_baseline(
    train_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    label_names: List[str],
) -> Dict[str, Any]:
    counts = Counter(r["label"] for r in train_records)
    maj_label = counts.most_common(1)[0][0]
    y_true = [r["label"] for r in test_records]
    y_pred = [maj_label] * len(test_records)
    metrics = compute_classification_metrics(y_true, y_pred, label_names)
    metrics["majority_class"] = label_names[maj_label]
    return metrics


def train_eval_tfidf_lr(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    label_names: List[str],
    cfg: Dict[str, Any],
    run_ablation: bool = True,
    ngram_range: Tuple[int, int] = (1, 2),
    class_weight: Optional[str] = "balanced",
) -> Dict[str, Any]:
    logger = get_logger("baselines.tfidf")
    tcfg = cfg["baselines"]["tfidf"]
    seed = int(cfg.get("seed", 42))

    x_tr = _format_pair(train_records)
    y_tr = [r["label"] for r in train_records]
    x_va = _format_pair(val_records)
    y_va = [r["label"] for r in val_records]
    x_te = _format_pair(test_records)
    y_te = [r["label"] for r in test_records]

    configs = (
        [
            {"ngram_range": (1, 1), "class_weight": None, "tag": "unigram_unweighted"},
            {"ngram_range": (1, 1), "class_weight": "balanced", "tag": "unigram_balanced"},
            {"ngram_range": (1, 2), "class_weight": None, "tag": "unigram+bigram_unweighted"},
            {"ngram_range": (1, 2), "class_weight": "balanced", "tag": "unigram+bigram_balanced"},
        ]
        if run_ablation
        else [{"ngram_range": ngram_range, "class_weight": class_weight, "tag": "fixed"}]
    )

    ablation_rows = []
    best_bundle: Optional[Dict[str, Any]] = None
    best_val_f1 = -1.0

    for item in configs:
        t0 = time.time()
        vec = TfidfVectorizer(
            ngram_range=item["ngram_range"],
            max_features=int(tcfg.get("max_features", 30000)),
            min_df=int(tcfg.get("min_df", 2)),
            sublinear_tf=True,
        )
        X_tr = vec.fit_transform(x_tr)
        X_va = vec.transform(x_va)
        X_te = vec.transform(x_te)

        clf = LogisticRegression(
            C=float(tcfg.get("C", 1.0)),
            max_iter=int(tcfg.get("max_iter", 1000)),
            class_weight=item["class_weight"],
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        va_pred = clf.predict(X_va)
        te_pred = clf.predict(X_te)
        te_prob = clf.predict_proba(X_te)

        va_m = compute_classification_metrics(y_va, va_pred, label_names)
        te_m = compute_classification_metrics(y_te, te_pred, label_names)
        elapsed = round(time.time() - t0, 2)

        row = {
            "config": item["tag"],
            "ngram": str(item["ngram_range"]),
            "class_weight": str(item["class_weight"]),
            "val_accuracy": va_m["accuracy"],
            "val_macro_f1": va_m["macro_f1"],
            "test_accuracy": te_m["accuracy"],
            "test_macro_f1": te_m["macro_f1"],
            "elapsed_sec": elapsed,
        }
        ablation_rows.append(row)
        logger.info("TF-IDF [%s] val_f1=%.4f test_f1=%.4f (%.2fs)", item["tag"], va_m["macro_f1"], te_m["macro_f1"], elapsed)

        if va_m["macro_f1"] > best_val_f1:
            best_val_f1 = va_m["macro_f1"]
            best_bundle = {
                "tag": item["tag"],
                "ngram_range": item["ngram_range"],
                "class_weight": item["class_weight"],
                "vectorizer": vec,
                "classifier": clf,
                "val_metrics": va_m,
                "test_metrics": te_m,
                "test_pred": te_pred.tolist(),
                "test_prob": te_prob.tolist(),
                "elapsed_sec": elapsed,
            }

    assert best_bundle is not None
    return {"ablation": ablation_rows, "best": best_bundle}


def _extract_top_tfidf_features(
    vec: TfidfVectorizer,
    clf: LogisticRegression,
    label_names: List[str],
    top_k: int = 20,
) -> Dict[str, Any]:
    names = np.asarray(vec.get_feature_names_out())
    coef = clf.coef_
    out: Dict[str, Any] = {}
    if coef.shape[0] == 1 and len(label_names) == 2:
        w = coef[0]
        pos_idx = np.argsort(w)[-top_k:][::-1]
        neg_idx = np.argsort(w)[:top_k]
        out[label_names[1]] = [{"feature": str(names[i]), "weight": round(float(w[i]), 4)} for i in pos_idx]
        out[label_names[0]] = [{"feature": str(names[i]), "weight": round(float(-w[i]), 4)} for i in neg_idx]
    else:
        for cls_idx, cls_name in enumerate(label_names):
            w = coef[cls_idx]
            pos_idx = np.argsort(w)[-top_k:][::-1]
            out[cls_name] = [{"feature": str(names[i]), "weight": round(float(w[i]), 4)} for i in pos_idx]
    return out


def _build_interaction_features(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.concatenate([u, v, np.abs(u - v), u * v], axis=1)


def train_eval_st_lr(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    label_names: List[str],
    cfg: Dict[str, Any],
    encoder: Optional[SentenceTransformer] = None,
) -> Dict[str, Any]:
    logger = get_logger("baselines.st_lr")
    scfg = cfg["baselines"]["sentence_transformer"]
    seed = int(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = int(scfg.get("batch_size", 128))

    t0 = time.time()
    if encoder is None:
        logger.info("Loading SentenceTransformer %s on %s...", scfg["model_name"], device)
        encoder = SentenceTransformer(scfg["model_name"], device=device)

    def _encode_split(recs: List[Dict[str, Any]]) -> np.ndarray:
        q_texts = [r["text_a"] for r in recs]
        a_texts = [r["text_b"] for r in recs]
        u = encoder.encode(q_texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
        v = encoder.encode(a_texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
        return _build_interaction_features(u, v)

    X_tr = _encode_split(train_records)
    X_va = _encode_split(val_records)
    X_te = _encode_split(test_records)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    y_tr = [r["label"] for r in train_records]
    y_va = [r["label"] for r in val_records]
    y_te = [r["label"] for r in test_records]

    clf = LogisticRegression(
        C=float(scfg.get("C", 1.0)),
        max_iter=int(scfg.get("max_iter", 1000)),
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(X_tr_s, y_tr)
    va_pred = clf.predict(X_va_s)
    te_pred = clf.predict(X_te_s)
    te_prob = clf.predict_proba(X_te_s)
    elapsed = round(time.time() - t0, 2)

    va_m = compute_classification_metrics(y_va, va_pred, label_names)
    te_m = compute_classification_metrics(y_te, te_pred, label_names)
    logger.info("ST+LR (%s) dim=%d val_f1=%.4f test_f1=%.4f (%.2fs)", scfg["model_name"], X_tr.shape[1], va_m["macro_f1"], te_m["macro_f1"], elapsed)

    return {
        "model_name": scfg["model_name"],
        "feature_dim": int(X_tr.shape[1]),
        "encoder": encoder,
        "scaler": scaler,
        "classifier": clf,
        "val_metrics": va_m,
        "test_metrics": te_m,
        "test_pred": te_pred.tolist(),
        "test_prob": te_prob.tolist(),
        "elapsed_sec": elapsed,
    }


def _save_prediction_rows(
    records: List[Dict[str, Any]],
    preds: List[int],
    probs: List[List[float]],
    out_path: str,
) -> None:
    rows = []
    for r, p, pr in zip(records, preds, probs):
        row: Dict[str, Any] = {
            "sample_id": r["sample_id"],
            "gold": r["label"],
            "prediction": int(p),
            "correct": int(int(p) == int(r["label"])),
            "answer_word_len": len(r["text_b"].split()),
        }
        for i, pv in enumerate(pr):
            row[f"prob_{i}"] = round(float(pv), 4)
        rows.append(row)
    save_csv(rows, out_path)


def run_qevasion_baselines(
    qev_data: Dict[str, Any],
    qnli_data: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    logger = get_logger("baselines")
    res_dir = cfg["paths"]["results_dir"]
    qev_labels = qev_data["label_names"]

    maj_qev = run_majority_baseline(qev_data["train"], qev_data["test"], qev_labels)
    maj_qnli = run_majority_baseline(qnli_data["train"], qnli_data["test"], qnli_data["label_names"])
    logger.info("Majority QEvasion acc=%.4f f1=%.4f | QNLI acc=%.4f f1=%.4f", maj_qev["accuracy"], maj_qev["macro_f1"], maj_qnli["accuracy"], maj_qnli["macro_f1"])

    tfidf_res = train_eval_tfidf_lr(
        qev_data["train"], qev_data["val"], qev_data["test"], qev_labels, cfg, run_ablation=True
    )
    save_csv(tfidf_res["ablation"], f"{res_dir}/tfidf_ablation.csv")
    best_tfidf = tfidf_res["best"]
    _save_prediction_rows(qev_data["test"], best_tfidf["test_pred"], best_tfidf["test_prob"], f"{res_dir}/predictions_tfidf.csv")
    top_feats = _extract_top_tfidf_features(best_tfidf["vectorizer"], best_tfidf["classifier"], qev_labels)
    save_json(top_feats, f"{res_dir}/tfidf_top_features.json")

    st_res = train_eval_st_lr(
        qev_data["train"], qev_data["val"], qev_data["test"], qev_labels, cfg
    )
    _save_prediction_rows(qev_data["test"], st_res["test_pred"], st_res["test_prob"], f"{res_dir}/predictions_st_lr.csv")

    return {
        "majority_qevasion": maj_qev,
        "majority_qnli": maj_qnli,
        "tfidf_qevasion": best_tfidf,
        "tfidf_ablation": tfidf_res["ablation"],
        "st_qevasion": st_res,
    }
