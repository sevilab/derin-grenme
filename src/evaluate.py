"""
Ortak değerlendirme kodu: tüm modeller sonuçlarını aynı ölçütlerle hesaplar ve reports/ altına aynı formatta yazar.

Çok etiketli (Appen, Türkçe):
    probs = model'in test olasılıkları (n_örnek x n_etiket)
    thr   = tune_thresholds(y_val, val_probs)          # her etiket için val'de F1'i en büyük eşik
    res   = multilabel_report(y_test, probs, labels, thr)
    save_results(res, model="textcnn", dataset="appen", setting="tuned_thr", probs=probs)

Tek etiketli (HumAID):
    res = multiclass_report(y_test, probs, classes)
    save_results(res, model="textcnn", dataset="humaid", setting="loeo_fire")

Çıktılar:
    reports/results_summary.csv          -> her koşu tek satır (model, veri, ayar, mikro/makro F1 ...). Rapor tablosu buradan.
    reports/results/<dataset>__<model>__<setting>.json   -> tüm ölçütler + etiket bazlı P/R/F1
    reports/preds/<dataset>__<model>__<setting>.npy      -> test olasılıkları (hata analizi / Gradio eşiği için)
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


# ----------------------------------------------------------------------------
# Eşik ayarı (çok etiketli)
# ----------------------------------------------------------------------------
def tune_thresholds(y_true, probs, grid=None, default=0.5):
    """Her etiket için val setinde F1'i en büyük yapan eşiği seçer.
    Val'de hiç pozitif örneği olmayan etiket için default kullanılır."""
    grid = np.arange(0.05, 0.96, 0.05) if grid is None else grid
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    thr = np.full(y_true.shape[1], default, dtype=float)
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0:
            continue
        scores = [f1_score(y_true[:, j], probs[:, j] >= t, zero_division=0) for t in grid]
        thr[j] = float(grid[int(np.argmax(scores))])
    return thr


# ----------------------------------------------------------------------------
# Raporlar
# ----------------------------------------------------------------------------
def multilabel_report(y_true, probs, labels, thresholds=0.5):
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    thr = np.broadcast_to(np.asarray(thresholds, dtype=float), (y_true.shape[1],))
    y_pred = (probs >= thr).astype(int)

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    per_label = {}
    aucs = []
    for j, name in enumerate(labels):
        auc = None
        if 0 < y_true[:, j].sum() < len(y_true):
            auc = float(roc_auc_score(y_true[:, j], probs[:, j]))
            aucs.append(auc)
        per_label[name] = {"precision": float(p[j]), "recall": float(r[j]), "f1": float(f[j]),
                           "support": int(s[j]), "threshold": float(thr[j]), "roc_auc": auc}

    # Makro F1 yalnızca test'te pozitifi olan etiketler üzerinden (pozitifi olmayan etiket F1=0 sayılıp ortalamayı bozmasın)
    has_pos = s > 0
    return {
        "task": "multilabel",
        "n_test": int(len(y_true)),
        "n_labels": len(labels),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f[has_pos].mean()) if has_pos.any() else 0.0,
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "micro_precision": float(precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)[0]),
        "micro_recall": float(precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)[1]),
        "macro_roc_auc": float(np.mean(aucs)) if aucs else None,
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "per_label": per_label,
    }


def multiclass_report(y_true, probs, classes):
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    y_pred = probs.argmax(axis=1)
    idx = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=idx, average=None, zero_division=0)
    has_pos = s > 0
    return {
        "task": "multiclass",
        "n_test": int(len(y_true)),
        "n_labels": len(classes),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "micro_f1": float(f1_score(y_true, y_pred, labels=idx, average="micro", zero_division=0)),
        "macro_f1": float(f[has_pos].mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=idx, average="weighted", zero_division=0)),
        "per_label": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
    }


# ----------------------------------------------------------------------------
# Kaydetme
# ----------------------------------------------------------------------------
SUMMARY_COLS = ["model", "dataset", "setting", "task", "n_train", "n_test", "micro_f1", "macro_f1",
                "weighted_f1", "samples_f1", "accuracy", "macro_roc_auc", "notes", "time"]


def save_results(res, model, dataset, setting="default", n_train=None, probs=None, notes="", extra=None,
                 reports_dir=REPORTS):
    """Sonucu JSON'a yazar ve results_summary.csv'ye ekler.
    Aynı (model, dataset, setting) tekrar koşulursa eski satır güncellenir."""
    reports_dir = Path(reports_dir)
    (reports_dir / "results").mkdir(parents=True, exist_ok=True)
    run_id = f"{dataset}__{model}__{setting}"

    payload = {"model": model, "dataset": dataset, "setting": setting, "n_train": n_train,
               "notes": notes, "time": datetime.now().isoformat(timespec="seconds"), **res}
    if extra:
        payload["extra"] = extra
    (reports_dir / "results" / f"{run_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if probs is not None:
        (reports_dir / "preds").mkdir(parents=True, exist_ok=True)
        np.save(reports_dir / "preds" / f"{run_id}.npy", np.asarray(probs, dtype=np.float32))

    row = {c: payload.get(c) for c in SUMMARY_COLS}
    summary = reports_dir / "results_summary.csv"
    if summary.exists():
        df = pd.read_csv(summary, keep_default_na=False)
        df = df[~((df["model"] == model) & (df["dataset"] == dataset) & (df["setting"] == setting))]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row], columns=SUMMARY_COLS)
    df.to_csv(summary, index=False, float_format="%.4f")
    return run_id


def print_report(res, title=""):
    line = f"{title:<45}"
    if res["task"] == "multiclass":
        line += f" acc={res['accuracy']:.4f}"
    line += f" micro-F1={res['micro_f1']:.4f} macro-F1={res['macro_f1']:.4f} weighted-F1={res['weighted_f1']:.4f}"
    print(line)


def per_label_table(res):
    """Etiket bazlı sonuçları DataFrame olarak döndürür (rapor/grafik için)."""
    return pd.DataFrame(res["per_label"]).T.sort_values("support", ascending=False)
