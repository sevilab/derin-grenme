"""
Adım 5 - Önceden eğitilmiş transformer ince ayarı: DistilBERT (distilbert-base-uncased).
Adım 6'da (XLM-R) aynı eğitim kodu kullanılacak; şimdilik yalnızca DistilBERT deneyleri var.

Sıfırdan modellerden (TextCNN, BiLSTM) farkı: model Wikipedia + kitaplarla önceden eğitilmiş 66 M parametreli bir
dil modeli; biz yalnızca üstüne bir sınıflandırma katmanı ekleyip tüm ağı birkaç epoch ince ayarlıyoruz.

Eğitim:
    AdamW (lr 5e-5, weight decay 0.01), ilk %10 adımda ısınma sonra doğrusal azalma, batch 32, max_len 128,
    en fazla 4 epoch, sabır 2. En iyi epoch val'e göre (TextCNN/BiLSTM ile aynı ölçüt:
    Appen makro ortalama kesinlik, HumAID makro-F1). GPU'da fp16 (karışık duyarlık).
    Kayıp: çok etiketli BCE, tek etiketli çapraz entropi (sıfırdan modellerle aynı).

Çalıştırma (proje kökünden):
    python -m src.transformer --exp appen
    python -m src.transformer --exp humaid                       # 5 eğitim: afet içi + 4 LOEO
    python -m src.transformer --exp humaid --test-event fire     # yalnızca biri (Colab oturumu kopmasın diye)
    python -m src.transformer --exp appen --quick --reports-dir deneme/reports --models-dir deneme/models

Sonuçlar "distilbert" model adıyla kaydedilir.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import EVENTS, ROOT, SEED, load_humaid, load_multilabel
from src.evaluate import (REPORTS, multiclass_report, multilabel_report, print_report, save_results,
                          tune_thresholds)
from src.train_utils import DEVICE, set_seed, val_score

CHECKPOINTS = {"distilbert": "distilbert-base-uncased"}
MAX_LEN = 128
USE_AMP = DEVICE.type == "cuda"


# ----------------------------------------------------------------------------
# Metin -> alt kelime (subword) indisleri
# ----------------------------------------------------------------------------
def tokenize(tokenizer, texts):
    """Dolgusuz liste döner; dolgu her batch'te o batch'in en uzun metnine göre yapılır (daha hızlı)."""
    return tokenizer(list(texts), truncation=True, max_length=MAX_LEN)["input_ids"]


def make_batch(ids_list, pad_id):
    n = max(len(x) for x in ids_list)
    ids = torch.full((len(ids_list), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids_list), n), dtype=torch.long)
    for i, x in enumerate(ids_list):
        ids[i, :len(x)] = torch.tensor(x)
        mask[i, :len(x)] = 1
    return ids.to(DEVICE), mask.to(DEVICE)


def forward(model, ids, mask):
    with torch.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
        return model(input_ids=ids, attention_mask=mask).logits.float()


@torch.no_grad()
def predict_logits(model, ids_list, pad_id, batch_size=128):
    model.eval()
    order = np.argsort([len(x) for x in ids_list])      # benzer uzunluklar aynı batch'e: daha az dolgu
    out = torch.empty((len(ids_list), model.config.num_labels))
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        out[torch.from_numpy(idx)] = forward(model, *make_batch([ids_list[j] for j in idx], pad_id)).cpu()
    return out


def to_proba(logits, task):
    return (torch.sigmoid(logits) if task == "multilabel" else torch.softmax(logits, dim=1)).numpy()


# ----------------------------------------------------------------------------
# Eğitim
# ----------------------------------------------------------------------------
def train(model, ids_tr, ytr, ids_va, yva, task, pad_id, epochs=4, patience=2, lr=5e-5, batch_size=32,
          warmup=0.1, weight_decay=0.01):
    """Her epoch sonunda val skoru; en iyi epoch'un ağırlıkları geri yüklenir. Dönüş: (model, epoch geçmişi)"""
    model.to(DEVICE)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
               "weight_decay": weight_decay},
              {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=lr)
    total_steps = epochs * math.ceil(len(ids_tr) / batch_size)
    warm = max(1, int(warmup * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / warm if s < warm else max(0.0, (total_steps - s) / max(1, total_steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    loss_fn = nn.BCEWithLogitsLoss() if task == "multilabel" else nn.CrossEntropyLoss()
    Y = torch.from_numpy(np.asarray(ytr)).to(torch.float32 if task == "multilabel" else torch.int64)
    Yva = torch.from_numpy(np.asarray(yva)).to(torch.float32 if task == "multilabel" else torch.int64)

    history, best_score, best_state, best_epoch = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = np.random.permutation(len(ids_tr))
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            ids, mask = make_batch([ids_tr[j] for j in idx], pad_id)
            optimizer.zero_grad()
            loss = loss_fn(forward(model, ids, mask), Y[torch.from_numpy(idx)].to(DEVICE))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(idx)

        logits = predict_logits(model, ids_va, pad_id)
        row = {"epoch": epoch, "train_loss": total / len(ids_tr), "val_loss": loss_fn(logits, Yva).item(),
               "val_score": val_score(yva, to_proba(logits, task), task), "sn": round(time.time() - t0, 1)}
        history.append(row)
        print(f"    epoch {epoch}  train_loss={row['train_loss']:.4f}  val_loss={row['val_loss']:.4f}"
              f"  val_skor={row['val_score']:.4f}  ({row['sn']:.0f} sn)", flush=True)

        if row["val_score"] > best_score:
            best_score, best_epoch = row["val_score"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    print(f"    en iyi epoch: {best_epoch} (val_skor={best_score:.4f})")
    return model, history


# ----------------------------------------------------------------------------
# Deneyler
# ----------------------------------------------------------------------------
def shrink(d, quick):
    """--quick: kodun çalıştığını denemek için az veri (CPU'da da birkaç dakikada biter)."""
    if quick:
        for s, n in [("train", 300), ("val", 100), ("test", 200)]:
            idx = np.random.RandomState(SEED).permutation(len(d[s]["text"]))[:n]
            d[s] = {"text": [d[s]["text"][i] for i in idx], "y": d[s]["y"][idx],
                    "df": d[s]["df"].iloc[idx].reset_index(drop=True)}
    return d


def fit(d, task, args):
    set_seed(SEED)
    ckpt = CHECKPOINTS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    ids = {s: tokenize(tokenizer, d[s]["text"]) for s in ["train", "val", "test"]}
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=len(d["labels"]))
    model, history = train(model, ids["train"], d["train"]["y"], ids["val"], d["val"]["y"], task,
                           tokenizer.pad_token_id, epochs=1 if args.quick else args.epochs, lr=args.lr,
                           batch_size=args.batch_size)
    return model, tokenizer, ids, history


def run_info(args, history):
    return {"checkpoint": CHECKPOINTS[args.model], "max_len": MAX_LEN, "lr": args.lr, "batch_size": args.batch_size,
            "max_epochs": args.epochs, "history": history}


def exp_appen(args):
    print("=" * 70 + f"\n{args.model.upper()} - APPEN (34 etiket)\n" + "=" * 70)
    t0 = time.time()
    d = shrink(load_multilabel("appen"), args.quick)
    model, tokenizer, ids, history = fit(d, "multilabel", args)
    pad = tokenizer.pad_token_id
    thr = tune_thresholds(d["val"]["y"], to_proba(predict_logits(model, ids["val"], pad), "multilabel"))
    pte = to_proba(predict_logits(model, ids["test"], pad), "multilabel")
    extra = {**run_info(args, history), "n_params": sum(p.numel() for p in model.parameters())}
    for setting, t in [("thr0.5", 0.5), ("tuned_thr", thr)]:
        res = multilabel_report(d["test"]["y"], pte, d["labels"], t)
        save_results(res, args.model, "appen", setting, n_train=len(d["train"]["text"]), probs=pte, extra=extra,
                     reports_dir=args.reports_dir)
        print_report(res, f"  appen / {setting}")

    # Uygulamada (Gradio) kullanmak için: model + tokenizer + etiketler + eşikler aynı klasörde
    out = Path(args.models_dir) / f"{args.model}_appen"
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "labels_thresholds.json").write_text(
        json.dumps({"labels": d["labels"], "thresholds": thr.tolist(), "max_len": MAX_LEN}, ensure_ascii=False),
        encoding="utf-8")
    print(f"  model kaydedildi: {out}\n  süre: {(time.time() - t0) / 60:.1f} dk")


def exp_humaid(args):
    print("=" * 70 + f"\n{args.model.upper()} - HUMAID (9 sınıf)\n" + "=" * 70)
    events = [None] + EVENTS if args.test_event == "all" else \
        [None if args.test_event == "in_domain" else args.test_event]
    for test_event in events:
        setting = "in_domain" if test_event is None else f"loeo_{test_event}"
        print(f"-- {setting}")
        t0 = time.time()
        h = shrink(load_humaid(test_event), args.quick)
        model, tokenizer, ids, history = fit(h, "multiclass", args)
        pte = to_proba(predict_logits(model, ids["test"], tokenizer.pad_token_id), "multiclass")
        res = multiclass_report(h["test"]["y"], pte, h["labels"])

        extra = {**run_info(args, history), "test_event": test_event}
        if test_event is None:  # LOEO ile aynı test seti üzerinde karşılaştırmak için afet bazlı skor
            ev = np.array(h["test"]["df"]["event"])
            extra["per_event_macro_f1"] = {
                e: multiclass_report(h["test"]["y"][ev == e], pte[ev == e], h["labels"])["macro_f1"] for e in EVENTS}
        save_results(res, args.model, "humaid", setting, n_train=len(h["train"]["text"]), probs=pte, extra=extra,
                     reports_dir=args.reports_dir)
        print_report(res, f"  humaid / {setting}")
        if test_event is None:
            print("    afet bazlı macro-F1:", {k: round(v, 4) for k, v in extra["per_event_macro_f1"].items()})
        print(f"    süre: {(time.time() - t0) / 60:.1f} dk")
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


EXPERIMENTS = {"appen": exp_appen, "humaid": exp_humaid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CHECKPOINTS), default="distilbert")
    ap.add_argument("--exp", choices=list(EXPERIMENTS) + ["all"], default="appen")
    ap.add_argument("--test-event", choices=["all", "in_domain"] + EVENTS, default="all",
                    help="HumAID: hepsi veya yalnızca bir ayar")
    ap.add_argument("--epochs", type=int, default=4, help="en fazla epoch (sabır 2 ile erken durdurma)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="az veri + 1 epoch; sadece kod testi, sonuçları kullanmayın")
    ap.add_argument("--reports-dir", default=str(REPORTS))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    args = ap.parse_args()
    if args.quick and Path(args.reports_dir).resolve() == REPORTS.resolve():
        ap.error("--quick gerçek sonuçların üzerine yazmasın diye ayrı bir --reports-dir ve --models-dir ister")
    print(f"Cihaz: {DEVICE}  |  fp16: {USE_AMP}")
    for name, fn in EXPERIMENTS.items():
        if args.exp in ("all", name):
            fn(args)


if __name__ == "__main__":
    main()
