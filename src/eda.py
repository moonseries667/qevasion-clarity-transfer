from collections import Counter
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

from src.utils import (
    configure_cjk_font,
    get_logger,
    resolve_project_path,
    save_csv,
    save_json,
)


def _split_stats(records: List[Dict[str, Any]], label_names: List[str], name: str) -> Dict[str, Any]:
    n = len(records)
    q_words = [len(r["text_a"].split()) for r in records]
    a_words = [len(r["text_b"].split()) for r in records]
    q_chars = [len(r["text_a"]) for r in records]
    a_chars = [len(r["text_b"]) for r in records]
    empty_q = sum(1 for r in records if not r["text_a"])
    empty_a = sum(1 for r in records if not r["text_b"])
    dup_pairs = n - len({(r["text_a"], r["text_b"]) for r in records})

    counts = Counter(r["label"] for r in records)
    label_dist = {}
    for idx, lbl_name in enumerate(label_names):
        c = int(counts.get(idx, 0))
        label_dist[lbl_name] = {
            "count": c,
            "ratio": round(c / n, 4) if n else 0.0,
        }

    pres_counts = Counter(r.get("president", "") for r in records if r.get("president"))
    return {
        "split": name,
        "num_samples": n,
        "missing_text_a": empty_q,
        "missing_text_b": empty_a,
        "duplicate_pairs": dup_pairs,
        "avg_q_words": round(float(np.mean(q_words)), 2) if n else 0.0,
        "avg_q_chars": round(float(np.mean(q_chars)), 2) if n else 0.0,
        "avg_a_words": round(float(np.mean(a_words)), 2) if n else 0.0,
        "avg_a_chars": round(float(np.mean(a_chars)), 2) if n else 0.0,
        "a_words_p50": round(float(np.percentile(a_words, 50)), 1) if n else 0.0,
        "a_words_p90": round(float(np.percentile(a_words, 90)), 1) if n else 0.0,
        "a_words_p95": round(float(np.percentile(a_words, 95)), 1) if n else 0.0,
        "a_words_max": int(np.max(a_words)) if n else 0,
        "label_distribution": label_dist,
        "president_distribution": dict(pres_counts.most_common(15)),
        "_q_words": q_words,
        "_a_words": a_words,
    }


def _plot_label_distribution(
    qev_train_stats: Dict[str, Any],
    qev_test_stats: Dict[str, Any],
    qnli_train_stats: Dict[str, Any],
    qnli_test_stats: Dict[str, Any],
    out_path: str,
    dpi: int,
) -> None:
    configure_cjk_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#2b5c8f", "#d97724", "#c0392b"]

    # Left: QEvasion
    ax = axes[0]
    qev_labels = list(qev_train_stats["label_distribution"].keys())
    x = np.arange(len(qev_labels))
    w = 0.36
    tr_vals = [qev_train_stats["label_distribution"][k]["count"] for k in qev_labels]
    te_vals = [qev_test_stats["label_distribution"][k]["count"] for k in qev_labels]
    tr_pcts = [qev_train_stats["label_distribution"][k]["ratio"] * 100 for k in qev_labels]
    te_pcts = [qev_test_stats["label_distribution"][k]["ratio"] * 100 for k in qev_labels]

    b1 = ax.bar(x - w / 2, tr_vals, width=w, label="QEvasion Train+Val", color="#2b5c8f", alpha=0.9)
    b2 = ax.bar(x + w / 2, te_vals, width=w, label="QEvasion Test", color="#e07a5f", alpha=0.9)
    for rect, pct in zip(b1, tr_pcts):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 15, f"{int(h)}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    for rect, pct in zip(b2, te_pcts):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 15, f"{int(h)}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(qev_labels, fontsize=9.5)
    ax.set_ylabel("样本数量")
    ax.set_title("QEvasion 清晰度标签分布")
    ax.set_ylim(0, max(tr_vals + te_vals) * 1.22)
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: QNLI
    ax = axes[1]
    qnli_labels = list(qnli_train_stats["label_distribution"].keys())
    x2 = np.arange(len(qnli_labels))
    ntr_vals = [qnli_train_stats["label_distribution"][k]["count"] for k in qnli_labels]
    nte_vals = [qnli_test_stats["label_distribution"][k]["count"] for k in qnli_labels]
    ntr_pcts = [qnli_train_stats["label_distribution"][k]["ratio"] * 100 for k in qnli_labels]
    nte_pcts = [qnli_test_stats["label_distribution"][k]["ratio"] * 100 for k in qnli_labels]

    b3 = ax.bar(x2 - w / 2, ntr_vals, width=w, label="QNLI Train Pool", color=colors[0], alpha=0.9)
    b4 = ax.bar(x2 + w / 2, nte_vals, width=w, label="QNLI Test (Val)", color="#3d9970", alpha=0.9)
    for rect, pct in zip(b3, ntr_pcts):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 150, f"{int(h)}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    for rect, pct in zip(b4, nte_pcts):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 150, f"{int(h)}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(["entailment\n(含答案)", "not_entailment\n(不含答案)"], fontsize=9.5)
    ax.set_ylabel("样本数量")
    ax.set_title("QNLI 问答蕴含标签分布")
    ax.set_ylim(0, max(ntr_vals + nte_vals) * 1.22)
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    p = resolve_project_path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)


def _plot_length_distribution(
    qev_all_q_words: List[int],
    qev_all_a_words: List[int],
    out_path: str,
    dpi: int,
) -> None:
    configure_cjk_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: histogram of question and answer word lengths
    ax = axes[0]
    a_clipped = np.clip(qev_all_a_words, 0, 1200)
    q_clipped = np.clip(qev_all_q_words, 0, 300)
    ax.hist(a_clipped, bins=40, alpha=0.75, color="#2b5c8f", label="回答词数 (Answer)")
    ax.hist(q_clipped, bins=25, alpha=0.80, color="#e07a5f", label="问题词数 (Question)")
    # ~380 English words corresponds roughly to 512 subword tokens
    ax.axvline(380, color="#c0392b", linestyle="--", linewidth=1.8, label="512-Token 截断参考线 (~380词)")
    over_ratio = float(np.mean(np.array(qev_all_a_words) > 380)) * 100
    ax.text(395, ax.get_ylim()[1] * 0.65, f"超长回答占比:\n{over_ratio:.1f}%", color="#c0392b", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("词数 (Word Count)")
    ax.set_ylabel("样本频次")
    ax.set_title("QEvasion 问题与回答词长分布")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: boxplot comparison
    ax = axes[1]
    bp = ax.boxplot(
        [qev_all_q_words, qev_all_a_words],
        tick_labels=["Question", "Interview Answer"],
        patch_artist=True,
        showfliers=False,
    )
    for patch, col in zip(bp["boxes"], ["#e07a5f", "#2b5c8f"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(380, color="#c0392b", linestyle="--", linewidth=1.6, label="512-Token 截断线 (~380词)")
    ax.set_ylabel("词数 (Word Count, 不含离群点)")
    ax.set_title("QEvasion 文本长度箱线对比")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    p = resolve_project_path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)


def run_eda(qev_data: Dict[str, Any], qnli_data: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    logger = get_logger("eda")
    dpi = int(cfg.get("figures", {}).get("dpi", 300))

    qev_train_all = qev_data["train"] + qev_data["val"]
    s_qev_tr_all = _split_stats(qev_train_all, qev_data["label_names"], "QEvasion_train_val")
    s_qev_tr = _split_stats(qev_data["train"], qev_data["label_names"], "QEvasion_train")
    s_qev_val = _split_stats(qev_data["val"], qev_data["label_names"], "QEvasion_val")
    s_qev_te = _split_stats(qev_data["test"], qev_data["label_names"], "QEvasion_test")

    s_qnli_tr = _split_stats(qnli_data["train"], qnli_data["label_names"], "QNLI_train_pool")
    s_qnli_val = _split_stats(qnli_data["val"], qnli_data["label_names"], "QNLI_val")
    s_qnli_te = _split_stats(qnli_data["test"], qnli_data["label_names"], "QNLI_test")

    _plot_label_distribution(
        s_qev_tr_all,
        s_qev_te,
        s_qnli_tr,
        s_qnli_te,
        f"{cfg['paths']['figures_dir']}/fig1_label_distribution.png",
        dpi,
    )
    _plot_length_distribution(
        s_qev_tr_all["_q_words"] + s_qev_te["_q_words"],
        s_qev_tr_all["_a_words"] + s_qev_te["_a_words"],
        f"{cfg['paths']['figures_dir']}/fig2_length_distribution.png",
        dpi,
    )

    all_splits = [s_qev_tr_all, s_qev_tr, s_qev_val, s_qev_te, s_qnli_tr, s_qnli_val, s_qnli_te]
    table_rows = []
    clean_splits = {}
    for s in all_splits:
        q_words = s.pop("_q_words")
        a_words = s.pop("_a_words")
        del q_words, a_words
        clean_splits[s["split"]] = s
        lbl_str = "; ".join(f"{k}:{v['count']}({v['ratio']*100:.1f}%)" for k, v in s["label_distribution"].items())
        table_rows.append(
            {
                "split": s["split"],
                "num_samples": s["num_samples"],
                "missing_q": s["missing_text_a"],
                "missing_a": s["missing_text_b"],
                "duplicate_pairs": s["duplicate_pairs"],
                "avg_q_words": s["avg_q_words"],
                "avg_q_chars": s["avg_q_chars"],
                "avg_a_words": s["avg_a_words"],
                "avg_a_chars": s["avg_a_chars"],
                "a_words_p50": s["a_words_p50"],
                "a_words_p90": s["a_words_p90"],
                "a_words_p95": s["a_words_p95"],
                "label_distribution": lbl_str,
            }
        )

    out_json = {
        "qevasion_meta": qev_data["meta"],
        "qnli_meta": qnli_data["meta"],
        "splits": clean_splits,
    }
    save_json(out_json, f"{cfg['paths']['results_dir']}/dataset_stats.json")
    save_csv(table_rows, f"{cfg['paths']['results_dir']}/table1_data_stats.csv")
    logger.info("EDA completed: saved dataset_stats.json, table1_data_stats.csv, fig1, fig2.")
    return out_json
