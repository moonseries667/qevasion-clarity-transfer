import argparse
import os
import time
from typing import Any, Dict, List, Optional

if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from src.adapters import load_qevasion_data, load_qnli_data
from src.baselines import run_qevasion_baselines
from src.eda import run_eda
from src.train_transformer import run_qevasion_transformer
from src.transfer_and_efficiency import run_data_efficiency, run_transfer
from src.utils import (
    ensure_project_dirs,
    get_logger,
    load_config,
    resolve_project_path,
    save_csv,
    save_json,
    set_seed,
)


def _export_summary_tables(
    qev_baselines: Optional[Dict[str, Any]],
    qev_transformer: Optional[Dict[str, Any]],
    transfer_res: Optional[Dict[str, Any]],
    efficiency_res: Optional[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> None:
    res_dir = cfg["paths"]["results_dir"]
    log_dir = cfg["paths"]["logs_dir"]

    overall_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    all_metrics: Dict[str, Any] = {}

    def _add_model_metrics(name: str, metrics: Dict[str, Any], elapsed: float) -> None:
        all_metrics[name] = metrics
        overall_rows.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "elapsed_sec": round(elapsed, 2),
            }
        )
        for cls_name, cls_m in metrics["per_class"].items():
            per_class_rows.append(
                {
                    "model": name,
                    "class": cls_name,
                    "precision": cls_m["precision"],
                    "recall": cls_m["recall"],
                    "f1": cls_m["f1"],
                    "support": cls_m["support"],
                }
            )

    if qev_baselines:
        _add_model_metrics("Majority Baseline", qev_baselines["majority_qevasion"], 0.0)
        _add_model_metrics("TF-IDF + LR", qev_baselines["tfidf_qevasion"]["test_metrics"], qev_baselines["tfidf_qevasion"]["elapsed_sec"])
        _add_model_metrics("Sentence-Transformer + LR", qev_baselines["st_qevasion"]["test_metrics"], qev_baselines["st_qevasion"]["elapsed_sec"])

    if qev_transformer:
        imp = qev_transformer["improved"]
        _add_model_metrics(f"{imp['model_name']} (improved)", imp["test_metrics"], imp["elapsed_sec"])
        if qev_transformer.get("plain"):
            pl = qev_transformer["plain"]
            _add_model_metrics(f"{pl['model_name']} (plain)", pl["test_metrics"], pl["elapsed_sec"])

    if overall_rows:
        save_csv(overall_rows, f"{res_dir}/table3_overall.csv")
        save_csv(per_class_rows, f"{res_dir}/table4_per_class.csv")

    if transfer_res:
        all_metrics["transfer"] = transfer_res["rows"]
    if efficiency_res:
        all_metrics["data_efficiency"] = efficiency_res["rows"]

    save_json(all_metrics, f"{res_dir}/all_metrics.json")

    lines = ["=== QEvasion Clarity & QNLI Transfer Summary ==="]
    if overall_rows:
        lines.append("\n[Table 3] QEvasion Test Overall:")
        for r in overall_rows:
            lines.append(
                f"  - {r['model']:30s} | Acc={r['accuracy']:.4f} | Macro-P={r['macro_precision']:.4f} | Macro-R={r['macro_recall']:.4f} | Macro-F1={r['macro_f1']:.4f} ({r['elapsed_sec']}s)"
            )
    if transfer_res:
        lines.append("\n[Table 7] Cross-Task Transfer (QNLI Test):")
        for r in transfer_res["rows"]:
            lines.append(
                f"  - {r['setting']:25s} | {r['model']:24s} ({r.get('mapping', '')}) | Acc={r['accuracy']:.4f} | Macro-F1={r['macro_f1']:.4f}"
            )
    if efficiency_res:
        lines.append("\n[Data Efficiency] QNLI 10% / 30% / 100%:")
        for r in efficiency_res["rows"]:
            lines.append(
                f"  - {r['ratio_label']:4s} (n={r['n_train']:5d}) | {r['model']:24s} | Acc={r['accuracy']:.4f} | Macro-F1={r['macro_f1']:.4f}"
            )

    summary_path = resolve_project_path(f"{log_dir}/run_summary.txt")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="QEvasion Clarity Classification & QNLI Transfer Runner")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--stage", default="all", choices=["all", "eda", "baselines", "transformer", "transfer", "efficiency"])
    parser.add_argument("--model", default=None, help="Override transformer model name")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--qnli-pool-size", type=int, default=None, help="Override QNLI train pool size (0 for full)")
    parser.add_argument("--qnli-full", action="store_true", help="Use full QNLI training split")
    parser.add_argument("--run-plain-ft", action="store_true", help="Also run plain fine-tuning ablation")
    parser.add_argument("--verify-repro", action="store_true", help="Re-run deterministic check and write repro_check.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    dirs = ensure_project_dirs(cfg)
    logger = get_logger("run_all", log_file=dirs["logs_dir"] / "run_all.log")
    pool_override = 0 if args.qnli_full else args.qnli_pool_size

    t_start = time.time()
    logger.info("Starting stage=%s seed=%d HF_ENDPOINT=%s", args.stage, seed, os.environ.get("HF_ENDPOINT"))

    qev_data = load_qevasion_data(cfg)
    qnli_data = load_qnli_data(cfg, pool_size_override=pool_override)

    qev_baselines = None
    qev_transformer = None
    transfer_res = None
    efficiency_res = None

    if args.stage in ("all", "eda"):
        run_eda(qev_data, qnli_data, cfg)

    if args.stage in ("all", "baselines", "transformer", "transfer"):
        qev_baselines = run_qevasion_baselines(qev_data, qnli_data, cfg)

    if args.stage in ("all", "transformer", "transfer"):
        tfidf_cm = qev_baselines["tfidf_qevasion"]["test_metrics"]["confusion_matrix"] if qev_baselines else None
        st_cm = qev_baselines["st_qevasion"]["test_metrics"]["confusion_matrix"] if qev_baselines else None
        qev_transformer = run_qevasion_transformer(
            qev_data,
            cfg,
            tfidf_cm=tfidf_cm,
            st_cm=st_cm,
            model_override=args.model,
            run_plain_ablation=args.run_plain_ft,
        )

    if args.stage in ("all", "transfer"):
        transfer_res = run_transfer(qev_baselines, qev_transformer, qnli_data, cfg, model_override=args.model)

    if args.stage in ("all", "efficiency"):
        st_enc = qev_baselines["st_qevasion"]["encoder"] if qev_baselines else None
        efficiency_res = run_data_efficiency(qnli_data, cfg, model_override=args.model, st_encoder=st_enc)

    _export_summary_tables(qev_baselines, qev_transformer, transfer_res, efficiency_res, cfg)

    if args.verify_repro:
        set_seed(seed)
        repro_base = run_qevasion_baselines(qev_data, qnli_data, cfg)
        diff_tfidf = abs(
            repro_base["tfidf_qevasion"]["test_metrics"]["macro_f1"]
            - (qev_baselines["tfidf_qevasion"]["test_metrics"]["macro_f1"] if qev_baselines else 0.0)
        )
        diff_st = abs(
            repro_base["st_qevasion"]["test_metrics"]["macro_f1"]
            - (qev_baselines["st_qevasion"]["test_metrics"]["macro_f1"] if qev_baselines else 0.0)
        )
        repro_report = {
            "seed": seed,
            "tfidf_macro_f1_diff": round(float(diff_tfidf), 6),
            "st_lr_macro_f1_diff": round(float(diff_st), 6),
            "deterministic_pass": diff_tfidf < 1e-6 and diff_st < 1e-6,
        }
        save_json(repro_report, f"{cfg['paths']['results_dir']}/repro_check.json")
        logger.info("Reproducibility check: %s", repro_report)

    logger.info("Completed stage=%s in %.2fs", args.stage, time.time() - t_start)


if __name__ == "__main__":
    main()
