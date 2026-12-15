from collections import defaultdict
import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.utils import (
    compute_class_weights,
    compute_classification_metrics,
    configure_cjk_font,
    get_device_and_batch_config,
    get_logger,
    resolve_project_path,
    save_csv,
    save_json,
)


def encode_head_tail_pair(
    tokenizer: Any,
    question: str,
    answer: str,
    max_length: int = 512,
    question_max_tokens: int = 96,
    head_ratio: float = 0.65,
    use_head_tail: bool = True,
) -> Dict[str, List[int]]:
    if not use_head_tail:
        enc = tokenizer(
            question,
            answer,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }

    q_ids = tokenizer.encode(question, add_special_tokens=False)
    if len(q_ids) > question_max_tokens:
        q_ids = q_ids[:question_max_tokens]

    num_special = 4
    avail_a = max(16, max_length - len(q_ids) - num_special)

    a_ids = tokenizer.encode(answer, add_special_tokens=False)
    if len(a_ids) > avail_a:
        head_len = int(round(avail_a * head_ratio))
        tail_len = max(0, avail_a - head_len)
        a_ids = a_ids[:head_len] + (a_ids[-tail_len:] if tail_len > 0 else [])

    q_trunc = tokenizer.decode(q_ids, skip_special_tokens=True)
    a_trunc = tokenizer.decode(a_ids, skip_special_tokens=True)
    enc = tokenizer(
        q_trunc,
        a_trunc,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
    }


class PairTextDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer: Any,
        max_length: int,
        question_max_tokens: int,
        head_ratio: float,
        use_head_tail: bool,
    ) -> None:
        self.samples: List[Dict[str, Any]] = []
        for r in records:
            enc = encode_head_tail_pair(
                tokenizer,
                r["text_a"],
                r["text_b"],
                max_length=max_length,
                question_max_tokens=question_max_tokens,
                head_ratio=head_ratio,
                use_head_tail=use_head_tail,
            )
            enc["label"] = int(r["label"])
            self.samples.append(enc)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def _make_collate_fn(pad_token_id: int):
    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["label"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


@torch.no_grad()
def predict_transformer(
    model: nn.Module,
    records: List[Dict[str, Any]],
    tokenizer: Any,
    cfg: Dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
    use_head_tail: bool = True,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[List[int], np.ndarray]:
    tcfg = cfg["transformer"]
    ds = PairTextDataset(
        records,
        tokenizer,
        max_length=int(tcfg.get("max_length", 512)),
        question_max_tokens=int(tcfg.get("question_max_tokens", 96)),
        head_ratio=float(tcfg.get("head_ratio", 0.65)),
        use_head_tail=use_head_tail,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_make_collate_fn(pad_id))

    model.eval()
    all_probs = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    prob_arr = np.concatenate(all_probs, axis=0)
    preds = np.argmax(prob_arr, axis=-1).tolist()
    return preds, prob_arr


def train_transformer_classifier(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    label_names: List[str],
    cfg: Dict[str, Any],
    model_name: Optional[str] = None,
    epochs_override: Optional[int] = None,
    use_head_tail: bool = True,
    use_class_weights: bool = True,
    save_dir: Optional[str] = None,
    tag: str = "qevasion_improved",
) -> Dict[str, Any]:
    logger = get_logger(f"transformer.{tag}")
    tcfg = cfg["transformer"]
    mname = model_name or tcfg["model_name"]
    epochs = int(epochs_override if epochs_override is not None else tcfg.get("epochs", 5))
    lr = float(tcfg.get("lr", 2e-5))
    weight_decay = float(tcfg.get("weight_decay", 0.01))
    warmup_ratio = float(tcfg.get("warmup_ratio", 0.1))
    max_grad_norm = float(tcfg.get("max_grad_norm", 1.0))
    patience = int(tcfg.get("early_stopping_patience", 2))

    hw = get_device_and_batch_config(cfg)
    device = hw["device"]
    batch_size = hw["batch_size"]
    grad_accum = hw["grad_accum"]
    use_amp = hw["fp16"] or hw["bf16"]
    amp_dtype = torch.bfloat16 if hw["bf16"] else torch.float16

    logger.info(
        "Training [%s] base=%s device=%s (VRAM=%.2fGB) bs=%d accum=%d amp=%s head_tail=%s class_w=%s",
        tag, mname, hw["device_name"], hw["vram_gb"], batch_size, grad_accum, use_amp, use_head_tail, use_class_weights,
    )

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(mname)
    model = AutoModelForSequenceClassification.from_pretrained(mname, num_labels=len(label_names))
    model.to(device)
    logger.info("Loaded tokenizer & model in %.2fs", time.time() - t0)

    train_ds = PairTextDataset(
        train_records,
        tokenizer,
        max_length=int(tcfg.get("max_length", 512)),
        question_max_tokens=int(tcfg.get("question_max_tokens", 96)),
        head_ratio=float(tcfg.get("head_ratio", 0.65)),
        use_head_tail=use_head_tail,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=_make_collate_fn(pad_id))

    if use_class_weights:
        cw = compute_class_weights(
            [r["label"] for r in train_records],
            len(label_names),
            power=float(tcfg.get("class_weight_power", 0.5)),
        )
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))
        logger.info("Class weights: %s", [round(float(x), 3) for x in cw])
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * warmup_ratio), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=hw["fp16"])

    best_val_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    history = []

    train_start = time.time()
    for ep in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels) / grad_accum

            if hw["fp16"]:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(train_loader):
                if hw["fp16"]:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        va_preds, _ = predict_transformer(
            model, val_records, tokenizer, cfg, device,
            batch_size=max(16, batch_size * 2), use_head_tail=use_head_tail, use_amp=use_amp, amp_dtype=amp_dtype,
        )
        va_m = compute_classification_metrics([r["label"] for r in val_records], va_preds, label_names)
        avg_loss = round(total_loss / max(1, len(train_loader)), 4)
        ep_sec = round(time.time() - ep_start, 2)
        history.append({"epoch": ep, "train_loss": avg_loss, "val_accuracy": va_m["accuracy"], "val_macro_f1": va_m["macro_f1"], "elapsed_sec": ep_sec})
        logger.info("Epoch %d/%d | loss=%.4f val_acc=%.4f val_f1=%.4f (%.1fs)", ep, epochs, avg_loss, va_m["accuracy"], va_m["macro_f1"], ep_sec)

        if va_m["macro_f1"] > best_val_f1:
            best_val_f1 = va_m["macro_f1"]
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping triggered at epoch %d (patience=%d).", ep, patience)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    te_preds, te_probs = predict_transformer(
        model, test_records, tokenizer, cfg, device,
        batch_size=max(16, batch_size * 2), use_head_tail=use_head_tail, use_amp=use_amp, amp_dtype=amp_dtype,
    )
    te_m = compute_classification_metrics([r["label"] for r in test_records], te_preds, label_names)
    total_sec = round(time.time() - train_start, 2)
    logger.info("[%s] Best test_acc=%.4f test_macro_f1=%.4f (total %.1fs)", tag, te_m["accuracy"], te_m["macro_f1"], total_sec)

    if save_dir:
        ckpt_path = resolve_project_path(save_dir)
        ckpt_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_path)
        tokenizer.save_pretrained(ckpt_path)
        logger.info("Saved best checkpoint to %s", ckpt_path)

    return {
        "model_name": mname,
        "tag": tag,
        "history": history,
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_metrics": te_m,
        "test_pred": te_preds,
        "test_prob": te_probs.tolist(),
        "elapsed_sec": total_sec,
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "use_amp": use_amp,
        "amp_dtype": amp_dtype,
    }


def _plot_confusion_matrices(
    cms: List[Tuple[str, List[List[int]]]],
    label_names: List[str],
    out_path: str,
    dpi: int,
) -> None:
    configure_cjk_font()
    fig, axes = plt.subplots(1, len(cms), figsize=(5.2 * len(cms), 4.6))
    if len(cms) == 1:
        axes = [axes]
    short_names = ["Clear\nReply", "Ambivalent\nReply", "Clear\nNon-Reply"]

    for ax, (title, cm_raw) in zip(axes, cms):
        cm = np.asarray(cm_raw, dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1.0))
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(range(len(label_names)))
        ax.set_yticks(range(len(label_names)))
        ax.set_xticklabels(short_names, fontsize=8.5)
        ax.set_yticklabels(short_names, fontsize=8.5)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val_norm = cm_norm[i, j]
                cnt = int(cm[i, j])
                color = "white" if val_norm > 0.55 else "black"
                ax.text(j, i, f"{val_norm*100:.1f}%\n({cnt})", ha="center", va="center", color=color, fontsize=8.5)

    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03)
    plt.tight_layout()
    p = resolve_project_path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi)
    plt.close(fig)


def _group_and_length_analysis(
    records: List[Dict[str, Any]],
    preds: List[int],
    label_names: List[str],
) -> Dict[str, Any]:
    by_pres: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    by_len: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    for r, p in zip(records, preds):
        gold = int(r["label"])
        pres = r.get("president") or "Unknown"
        by_pres[pres].append((gold, int(p)))
        w = len(r["text_b"].split())
        bucket = "short(<80w)" if w < 80 else ("medium(80-250w)" if w <= 250 else "long(>250w)")
        by_len[bucket].append((gold, int(p)))

    def _eval_group(d: Dict[str, List[Tuple[int, int]]]) -> Dict[str, Any]:
        res = {}
        for k, pairs in d.items():
            ys = [x[0] for x in pairs]
            ps = [x[1] for x in pairs]
            m = compute_classification_metrics(ys, ps, label_names)
            res[k] = {"count": len(pairs), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
        return res

    return {"by_president": _eval_group(by_pres), "by_answer_length": _eval_group(by_len)}


def _extract_error_candidates(
    records: List[Dict[str, Any]],
    preds: List[int],
    probs: List[List[float]],
    label_names: List[str],
    min_count: int = 24,
) -> List[Dict[str, Any]]:
    errors = []
    for r, p, pr in zip(records, preds, probs):
        gold = int(r["label"])
        if int(p) != gold:
            conf = float(pr[int(p)])
            errors.append(
                {
                    "sample_id": r["sample_id"],
                    "gold_label": label_names[gold],
                    "pred_label": label_names[int(p)],
                    "pred_conf": round(conf, 4),
                    "evasion_label": r.get("evasion_label", ""),
                    "president": r.get("president", ""),
                    "answer_word_len": len(r["text_b"].split()),
                    "question": r["text_a"][:300],
                    "answer_preview": r["text_b"][:500],
                }
            )
    errors.sort(key=lambda x: x["pred_conf"], reverse=True)
    # Keep diverse confusion pairs first, then fill by confidence
    selected: List[Dict[str, Any]] = []
    seen_ids = set()
    pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for e in errors:
        pair = (e["gold_label"], e["pred_label"])
        if pair_counts[pair] < 4:
            selected.append(e)
            seen_ids.add(e["sample_id"])
            pair_counts[pair] += 1
    for e in errors:
        if len(selected) >= min_count:
            break
        if e["sample_id"] not in seen_ids:
            selected.append(e)
            seen_ids.add(e["sample_id"])
    return selected


def run_qevasion_transformer(
    qev_data: Dict[str, Any],
    cfg: Dict[str, Any],
    tfidf_cm: Optional[List[List[int]]] = None,
    st_cm: Optional[List[List[int]]] = None,
    model_override: Optional[str] = None,
    run_plain_ablation: bool = False,
) -> Dict[str, Any]:
    res_dir = cfg["paths"]["results_dir"]
    fig_dir = cfg["paths"]["figures_dir"]
    ckpt_dir = f"{cfg['paths']['checkpoints_dir']}/qevasion_best"
    qev_labels = qev_data["label_names"]

    improved = train_transformer_classifier(
        qev_data["train"],
        qev_data["val"],
        qev_data["test"],
        qev_labels,
        cfg,
        model_name=model_override,
        use_head_tail=True,
        use_class_weights=bool(cfg["transformer"].get("use_class_weights", True)),
        save_dir=ckpt_dir,
        tag="qevasion_improved",
    )

    pred_rows = []
    for r, p, pr in zip(qev_data["test"], improved["test_pred"], improved["test_prob"]):
        pred_rows.append(
            {
                "sample_id": r["sample_id"],
                "text_a": r["text_a"],
                "text_b": r["text_b"],
                "group": r["group"],
                "evasion_label": r.get("evasion_label", ""),
                "gold": r["label"],
                "prediction": int(p),
                "prob_0": round(float(pr[0]), 4),
                "prob_1": round(float(pr[1]), 4),
                "prob_2": round(float(pr[2]), 4),
                "answer_word_len": len(r["text_b"].split()),
            }
        )
    save_csv(pred_rows, f"{res_dir}/predictions_transformer.csv")

    cms = []
    if tfidf_cm is not None:
        cms.append(("TF-IDF + LR", tfidf_cm))
    if st_cm is not None:
        cms.append(("Sentence-Transformer + LR", st_cm))
    cms.append((f"{improved['model_name']} (改进微调)", improved["test_metrics"]["confusion_matrix"]))
    _plot_confusion_matrices(cms, qev_labels, f"{fig_dir}/fig3_confusion_matrix.png", int(cfg["figures"]["dpi"]))

    group_analysis = _group_and_length_analysis(qev_data["test"], improved["test_pred"], qev_labels)
    save_json(group_analysis, f"{res_dir}/group_length_analysis.json")

    err_cands = _extract_error_candidates(qev_data["test"], improved["test_pred"], improved["test_prob"], qev_labels)
    save_csv(err_cands, f"{res_dir}/error_candidates.csv")

    plain_res = None
    if run_plain_ablation:
        plain_res = train_transformer_classifier(
            qev_data["train"],
            qev_data["val"],
            qev_data["test"],
            qev_labels,
            cfg,
            model_name=model_override,
            use_head_tail=False,
            use_class_weights=False,
            save_dir=None,
            tag="qevasion_plain",
        )

    return {
        "improved": improved,
        "plain": plain_res,
        "group_length_analysis": group_analysis,
        "checkpoint_dir": ckpt_dir,
    }
