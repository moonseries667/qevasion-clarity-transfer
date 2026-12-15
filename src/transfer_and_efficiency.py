import time
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from src.adapters import stratified_subset
from src.baselines import _build_interaction_features, _format_pair, train_eval_st_lr, train_eval_tfidf_lr
from src.train_transformer import predict_transformer, train_transformer_classifier
from src.utils import (
    compute_classification_metrics,
    configure_cjk_font,
    get_logger,
    resolve_project_path,
    save_csv,
    save_json,
)

TRANSFER_LABEL_MAP = {0: 0, 1: 1, 2: 1}


def map_transfer_probs(probs: List[List[float]], mode: str = "argmax") -> List[int]:
    if mode == "threshold":
        return [0 if row[0] >= 0.5 else 1 for row in probs]
    return [TRANSFER_LABEL_MAP[int(np.argmax(row))] for row in probs]


def eval_direct_transfer(
    records: List[Dict[str, Any]],
    probs: List[List[float]],
    label_names: List[str],
    mode: str,
) -> Dict[str, Any]:
    preds = map_transfer_probs(probs, mode)
    return compute_classification_metrics([int(r["label"]) for r in records], preds, label_names)


def _tfidf_direct_probs(tfidf_bundle: Dict[str, Any], records: List[Dict[str, Any]]) -> List[List[float]]:
    X = tfidf_bundle["vectorizer"].transform(_format_pair(records))
    return tfidf_bundle["classifier"].predict_proba(X).tolist()


def _st_direct_probs(st_bundle: Dict[str, Any], records: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[List[float]]:
    enc = st_bundle["encoder"]
    bs = int(cfg["baselines"]["sentence_transformer"].get("batch_size", 128))
    u = enc.encode([r["text_a"] for r in records], batch_size=bs, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    v = enc.encode([r["text_b"] for r in records], batch_size=bs, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    X = _build_interaction_features(u, v)
    return st_bundle["classifier"].predict_proba(st_bundle["scaler"].transform(X)).tolist()


def _row(setting: str, model: str, metrics: Dict[str, Any], elapsed: float, **extra: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "setting": setting,
        "model": model,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "train_time_sec": round(elapsed, 2),
    }
    row.update(extra)
    return row


def run_transfer(
    qev_baselines: Dict[str, Any],
    qev_transformer: Dict[str, Any],
    qnli_data: Dict[str, Any],
    cfg: Dict[str, Any],
    model_override: Optional[str] = None,
) -> Dict[str, Any]:
    logger = get_logger("transfer")
    res_dir = cfg["paths"]["results_dir"]
    fig_dir = cfg["paths"]["figures_dir"]
    qnli_labels = qnli_data["label_names"]
    rows: List[Dict[str, Any]] = []

    imp = qev_transformer["improved"]
    rows.append(_row("1_original_task", "RoBERTa-base (improved)", imp["test_metrics"], imp["elapsed_sec"], target="QEvasion test", mapping="native"))
    rows.append(_row("1_original_task", "TF-IDF + LR", qev_baselines["tfidf_qevasion"]["test_metrics"], qev_baselines["tfidf_qevasion"]["elapsed_sec"], target="QEvasion test", mapping="native"))
    rows.append(_row("1_original_task", "ST + LR", qev_baselines["st_qevasion"]["test_metrics"], qev_baselines["st_qevasion"]["elapsed_sec"], target="QEvasion test", mapping="native"))

    tfidf_qnli_bundle = train_eval_tfidf_lr(
        qnli_data["train"], qnli_data["val"], qnli_data["test"], qnli_labels, cfg, run_ablation=False
    )
    tfidf_qnli = tfidf_qnli_bundle["best"]
    rows.append(_row("2_transfer_data_baseline", "TF-IDF + LR", tfidf_qnli["test_metrics"], tfidf_qnli["elapsed_sec"], target="QNLI test", mapping="native"))
    rows.append(_row("4_adapted_finetuning", "TF-IDF + LR", tfidf_qnli["test_metrics"], tfidf_qnli["elapsed_sec"], target="QNLI test", mapping="native"))

    for model_name, probs in (
        ("TF-IDF + LR", _tfidf_direct_probs(qev_baselines["tfidf_qevasion"], qnli_data["test"])),
        ("ST + LR", _st_direct_probs(qev_baselines["st_qevasion"], qnli_data["test"], cfg)),
    ):
        for mode in ("argmax", "threshold"):
            m = eval_direct_transfer(qnli_data["test"], probs, qnli_labels, mode)
            rows.append(_row("3_direct_transfer", model_name, m, 0.0, target="QNLI test", mapping=mode))
            logger.info("Direct transfer [%s/%s] acc=%.4f f1=%.4f", model_name, mode, m["accuracy"], m["macro_f1"])

    t0 = time.time()
    _, tr_prob_arr = predict_transformer(
        imp["model"], qnli_data["test"], imp["tokenizer"], cfg, imp["device"],
        use_head_tail=True, use_amp=imp["use_amp"], amp_dtype=imp["amp_dtype"],
    )
    infer_sec = time.time() - t0
    tr_probs = tr_prob_arr.tolist()
    for mode in ("argmax", "threshold"):
        m = eval_direct_transfer(qnli_data["test"], tr_probs, qnli_labels, mode)
        rows.append(_row("3_direct_transfer", "RoBERTa-base (improved)", m, infer_sec, target="QNLI test", mapping=mode))
        logger.info("Direct transfer [RoBERTa/%s] acc=%.4f f1=%.4f", mode, m["accuracy"], m["macro_f1"])

    st_qnli = train_eval_st_lr(
        qnli_data["train"], qnli_data["val"], qnli_data["test"], qnli_labels, cfg, encoder=qev_baselines["st_qevasion"]["encoder"]
    )
    rows.append(_row("4_adapted_finetuning", "ST + LR", st_qnli["test_metrics"], st_qnli["elapsed_sec"], target="QNLI test", mapping="native"))

    roberta_qnli = train_transformer_classifier(
        qnli_data["train"], qnli_data["val"], qnli_data["test"], qnli_labels, cfg,
        model_name=model_override, epochs_override=int(cfg["transformer"].get("qnli_epochs", 3)),
        save_dir=f"{cfg['paths']['checkpoints_dir']}/qnli_best", tag="qnli_adapted",
    )
    rows.append(_row("4_adapted_finetuning", "RoBERTa-base (improved)", roberta_qnli["test_metrics"], roberta_qnli["elapsed_sec"], target="QNLI test", mapping="native"))

    save_csv(rows, f"{res_dir}/table7_transfer.csv")
    _plot_transfer_comparison(rows, f"{fig_dir}/fig4_transfer_comparison.png", int(cfg["figures"]["dpi"]))
    return {"rows": rows, "tfidf_qnli": tfidf_qnli, "st_qnli": st_qnli, "roberta_qnli": roberta_qnli}


def _plot_transfer_comparison(rows: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    configure_cjk_font()
    pick = [
        ("1_original_task", "RoBERTa-base (improved)", "原任务\nRoBERTa(QEvasion)"),
        ("2_transfer_data_baseline", "TF-IDF + LR", "迁移基线\nTF-IDF(QNLI)"),
        ("3_direct_transfer", "TF-IDF + LR", "直接迁移\nTF-IDF"),
        ("3_direct_transfer", "ST + LR", "直接迁移\nST+LR"),
        ("3_direct_transfer", "RoBERTa-base (improved)", "直接迁移\nRoBERTa"),
        ("4_adapted_finetuning", "TF-IDF + LR", "适配重训\nTF-IDF"),
        ("4_adapted_finetuning", "ST + LR", "适配重训\nST+LR"),
        ("4_adapted_finetuning", "RoBERTa-base (improved)", "适配重训\nRoBERTa"),
    ]
    labels, accs, f1s = [], [], []
    for setting, model, label in pick:
        cand = [r for r in rows if r["setting"] == setting and r["model"] == model]
        if not cand:
            continue
        r = cand[0]
        labels.append(label)
        accs.append(r["accuracy"])
        f1s.append(r["macro_f1"])

    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(13, 5.2))
    b1 = ax.bar(x - w / 2, accs, w, color="#2b5c8f", label="Accuracy")
    b2 = ax.bar(x + w / 2, f1s, w, color="#d97724", label="Macro-F1")
    for rect in list(b1) + list(b2):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.01, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.5, color="#7f8c8d", linestyle=":", linewidth=1.2, label="随机水平 (QNLI 二分类)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("指标值")
    ax.set_title("跨场景迁移对比：原任务 / 迁移数据基线 / 直接迁移 / 适配重训")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    p = resolve_project_path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)


def run_data_efficiency(
    qnli_data: Dict[str, Any],
    cfg: Dict[str, Any],
    model_override: Optional[str] = None,
    st_encoder: Optional[Any] = None,
) -> Dict[str, Any]:
    logger = get_logger("efficiency")
    res_dir = cfg["paths"]["results_dir"]
    fig_dir = cfg["paths"]["figures_dir"]
    labels = qnli_data["label_names"]
    seed = int(cfg.get("seed", 42))
    rows: List[Dict[str, Any]] = []

    for ratio in [float(r) for r in cfg["qnli"]["efficiency_ratios"]]:
        subset = stratified_subset(qnli_data["train"], ratio, seed)
        logger.info("Ratio %.0f%% -> %d training samples", ratio * 100, len(subset))

        tf = train_eval_tfidf_lr(subset, qnli_data["val"], qnli_data["test"], labels, cfg, run_ablation=False)["best"]
        st = train_eval_st_lr(subset, qnli_data["val"], qnli_data["test"], labels, cfg, encoder=st_encoder)
        if st_encoder is None:
            st_encoder = st["encoder"]
        rb = train_transformer_classifier(
            subset, qnli_data["val"], qnli_data["test"], labels, cfg,
            model_name=model_override, epochs_override=int(cfg["transformer"].get("qnli_epochs", 3)),
            tag=f"qnli_efficiency_{int(ratio * 100)}pct",
        )
        for name, res in (("TF-IDF + LR", tf), ("ST + LR", st), ("RoBERTa-base (improved)", rb)):
            m = res["test_metrics"]
            rows.append(
                {
                    "ratio": ratio,
                    "ratio_label": f"{int(ratio * 100)}%",
                    "n_train": len(subset),
                    "model": name,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "f1_entailment": m["per_class"][labels[0]]["f1"],
                    "f1_not_entailment": m["per_class"][labels[1]]["f1"],
                    "train_time_sec": res["elapsed_sec"],
                }
            )
            logger.info("[%5.0f%%] %-24s acc=%.4f f1=%.4f (%.1fs)", ratio * 100, name, m["accuracy"], m["macro_f1"], res["elapsed_sec"])

    save_csv(rows, f"{res_dir}/data_efficiency.csv")
    save_json(rows, f"{res_dir}/data_efficiency.json")
    _plot_data_efficiency(rows, f"{fig_dir}/fig5_data_efficiency_curve.png", int(cfg["figures"]["dpi"]))
    return {"rows": rows}


def _plot_data_efficiency(rows: List[Dict[str, Any]], out_path: str, dpi: int) -> None:
    configure_cjk_font()
    models = ["TF-IDF + LR", "ST + LR", "RoBERTa-base (improved)"]
    colors = {"TF-IDF + LR": "#e07a5f", "ST + LR": "#3d9970", "RoBERTa-base (improved)": "#2b5c8f"}
    markers = {"TF-IDF + LR": "s", "ST + LR": "^", "RoBERTa-base (improved)": "o"}
    ratios = sorted({r["ratio"] for r in rows})
    tick_labels = []
    for rt in ratios:
        cand = next(r for r in rows if r["ratio"] == rt)
        tick_labels.append(f"{cand['ratio_label']}\n(n={cand['n_train']})")
    xs = list(range(len(ratios)))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for ax, key, title in zip(axes, ("macro_f1", "accuracy"), ("Macro-F1", "Accuracy")):
        for model in models:
            ys = [next(r[key] for r in rows if r["ratio"] == rt and r["model"] == model) for rt in ratios]
            ax.plot(xs, ys, marker=markers[model], color=colors[model], linewidth=2.0, label=model)
            for xi, yi in zip(xs, ys):
                ax.text(xi, yi + 0.012, f"{yi:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(tick_labels, fontsize=9.5)
        ax.set_xlabel("QNLI 标注数据比例 (训练样本数)")
        ax.set_ylabel(title)
        ax.set_title(f"数据效率：{title} vs 标注比例")
        all_vals = [r[key] for r in rows]
        ax.set_ylim(min(all_vals) - 0.08, max(all_vals) + 0.08)
        ax.grid(linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, loc="lower right")
    plt.tight_layout()
    p = resolve_project_path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
