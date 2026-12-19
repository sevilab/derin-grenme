"""
Adım 5-6 - Önceden eğitilmiş transformer ince ayarı: DistilBERT ve XLM-R.

Sıfırdan modellerden (TextCNN, BiLSTM) farkı: model büyük metin derlemleriyle önceden eğitilmiş bir dil modeli;
biz yalnızca üstüne bir sınıflandırma katmanı ekleyip tüm ağı birkaç epoch ince ayarlıyoruz.
    distilbert : distilbert-base-uncased (66 M parametre, yalnızca İngilizce)
    xlmr       : xlm-roberta-base (278 M parametre, Türkçe dahil 100 dil) -> katkımız: İngilizce -> Türkçe aktarım

Eğitim:
    AdamW (lr: DistilBERT 5e-5, XLM-R 2e-5; weight decay 0.01), ilk %10 adımda ısınma sonra doğrusal azalma,
    max_len 128, GPU'da fp16. En iyi epoch val'e göre (TextCNN/BiLSTM ile aynı ölçüt: çok etiketli makro ortalama
    kesinlik, tek etiketli makro-F1). Kayıp: çok etiketli BCE, tek etiketli çapraz entropi.
    İngilizce setler: batch 32, en fazla 4 epoch, sabır 2.
    Türkçe öğrenme eğrisi: batch 16, sabır 3; az veride birkaç adımla öğrenemeyeceği için en fazla epoch
    train boyutuna göre: n=100 -> 20, n=500 -> 30, tümü (5.595) -> 15. Sınır yalnızca üst sınırdır, erken durdurma
    modeli doyduğu yerde durdurur. (İlk koşuda 20/10/5 idi; yalnızca-TR XLM-R n=500 ve tümünde sınıra takılıp hâlâ
    iyileşiyordu, bu yüzden iki model de yeni sınırlarla yeniden eğitildi.)

Deneyler:
    appen    : 34 etiket (Adım 5, DistilBERT)
    humaid   : afet içi + birini dışarıda bırak (Adım 5, DistilBERT)
    transfer : (yalnızca xlmr) Appen 8 ortak + ilgili ile İngilizce eğit -> Türkçe test setinde ZERO-SHOT.
               Eşikler İngilizce val'de ayarlanır: hiç Türkçe etiket kullanılmaz (taban modelle aynı düzen).
               Model models/xlmr_appen_common/ olarak kaydedilir (turkish --init için gerekli).
    turkish  : (yalnızca xlmr) Türkçe train'den 100 / 500 / tümü ile ince ayar -> öğrenme eğrisi.
               --init pretrained : xlm-roberta-base'den başla               -> model adı "xlmr"
               --init <klasör>   : transfer'de İngilizceyle eğitilmiş modelden başla -> "xlmr_from_appen"
               Eşikler Türkçe val'de ayarlanır (taban modelle aynı).

Çalıştırma (proje kökünden):
    python -m src.transformer --model distilbert --exp appen
    python -m src.transformer --model distilbert --exp humaid --test-event fire
    python -m src.transformer --model xlmr --exp transfer
    python -m src.transformer --model xlmr --exp turkish --init pretrained
    python -m src.transformer --model xlmr --exp turkish --init models/xlmr_appen_common
    python -m src.transformer --model xlmr --exp transfer --quick --reports-dir deneme/reports --models-dir deneme/models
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

from src.data import EVENTS, ROOT, SEED, load_humaid, load_multilabel, subsample
from src.evaluate import (REPORTS, multiclass_report, multilabel_report, print_report, save_results,
                          tune_thresholds)
from src.train_utils import DEVICE, set_seed, val_score

CHECKPOINTS = {"distilbert": "distilbert-base-uncased", "xlmr": "xlm-roberta-base"}
DEFAULT_LR = {"distilbert": 5e-5, "xlmr": 2e-5}
MAX_LEN = 128
USE_AMP = DEVICE.type == "cuda"
TR_SIZES = [100, 500, None]                      # None = Türkçe train'in tamamı
TR_EPOCHS = {100: 20, 500: 30, None: 15}        # ilk sürüm 20/10/5 idi: 500 ve tümünde yalnızca-TR model sınıra takıldı
TR_BATCH, TR_PATIENCE = 16, 3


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
        print(f"    epoch {epoch:>2}  train_loss={row['train_loss']:.4f}  val_loss={row['val_loss']:.4f}"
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
# Ortak yardımcılar
# ----------------------------------------------------------------------------
def shrink(d, quick):
    """--quick: kodun çalıştığını denemek için az veri (CPU'da da birkaç dakikada biter)."""
    if quick:
        for s, n in [("train", 300), ("val", 100), ("test", 200)]:
            idx = np.random.RandomState(SEED).permutation(len(d[s]["text"]))[:n]
            d[s] = {"text": [d[s]["text"][i] for i in idx], "y": d[s]["y"][idx],
                    "df": d[s]["df"].iloc[idx].reset_index(drop=True)}
    return d


def fit(d, task, args, init=None, epochs=None, batch_size=None, patience=2, extra_tests=()):
    """init: başlangıç ağırlıklarının klasörü (None -> Hugging Face'teki önceden eğitilmiş model).
    Tokenizer her zaman temel modelinki (ince ayar kelime dağarcığını değiştirmez).
    extra_tests: ayrıca alt kelimeye çevrilecek metin listeleri (ör. Türkçe test)."""
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINTS[args.model])
    ids = {s: tokenize(tokenizer, d[s]["text"]) for s in ["train", "val", "test"]}
    extra_ids = [tokenize(tokenizer, t) for t in extra_tests]
    model = AutoModelForSequenceClassification.from_pretrained(init or CHECKPOINTS[args.model],
                                                               num_labels=len(d["labels"]))
    epochs = 1 if args.quick else (epochs or args.epochs)
    model, history = train(model, ids["train"], d["train"]["y"], ids["val"], d["val"]["y"], task,
                           tokenizer.pad_token_id, epochs=epochs, patience=patience, lr=args.lr,
                           batch_size=batch_size or args.batch_size)
    return model, tokenizer, ids, extra_ids, history


def run_info(args, history, **kw):
    return {"checkpoint": CHECKPOINTS[args.model], "max_len": MAX_LEN, "lr": args.lr, "history": history,
            "batch_size": args.batch_size, "max_epochs": args.epochs, **kw}


def save_model(model, tokenizer, out, labels, thr):
    """Uygulama (Gradio) ve sonraki deneyler için: model + tokenizer + etiketler + eşikler aynı klasörde."""
    out = Path(out)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "labels_thresholds.json").write_text(
        json.dumps({"labels": labels, "thresholds": np.asarray(thr).tolist(), "max_len": MAX_LEN},
                   ensure_ascii=False), encoding="utf-8")
    print(f"  model kaydedildi: {out}")


def report_both(y, p, labels, thr, model_name, dataset, prefix, n_train, extra, args, notes=""):
    """Eşik 0.5 ve ayarlı eşik sonuçlarını kaydeder (taban modelle aynı setting adları)."""
    for setting, t in [("thr0.5", 0.5), ("tuned_thr", thr)]:
        res = multilabel_report(y, p, labels, t)
        save_results(res, model_name, dataset, f"{prefix}{setting}", n_train=n_train, probs=p, extra=extra,
                     notes=notes, reports_dir=args.reports_dir)
        print_report(res, f"  {dataset} / {prefix}{setting}")
        if setting == "tuned_thr":
            print(f"    makro ROC-AUC (eşikten bağımsız): {res['macro_roc_auc']:.4f}")


# ----------------------------------------------------------------------------
# Deneyler
# ----------------------------------------------------------------------------
def exp_appen(args):
    print("=" * 70 + f"\n{args.model.upper()} - APPEN (34 etiket)\n" + "=" * 70)
    t0 = time.time()
    d = shrink(load_multilabel("appen"), args.quick)
    model, tokenizer, ids, _, history = fit(d, "multilabel", args)
    pad = tokenizer.pad_token_id
    thr = tune_thresholds(d["val"]["y"], to_proba(predict_logits(model, ids["val"], pad), "multilabel"))
    pte = to_proba(predict_logits(model, ids["test"], pad), "multilabel")
    extra = run_info(args, history, n_params=sum(p.numel() for p in model.parameters()))
    report_both(d["test"]["y"], pte, d["labels"], thr, args.model, "appen", "", len(d["train"]["text"]), extra, args)
    save_model(model, tokenizer, Path(args.models_dir) / f"{args.model}_appen", d["labels"], thr)
    print(f"  süre: {(time.time() - t0) / 60:.1f} dk")


def exp_humaid(args):
    print("=" * 70 + f"\n{args.model.upper()} - HUMAID (9 sınıf)\n" + "=" * 70)
    events = [None] + EVENTS if args.test_event == "all" else \
        [None if args.test_event == "in_domain" else args.test_event]
    for test_event in events:
        setting = "in_domain" if test_event is None else f"loeo_{test_event}"
        print(f"-- {setting}")
        t0 = time.time()
        h = shrink(load_humaid(test_event), args.quick)
        model, tokenizer, ids, _, history = fit(h, "multiclass", args)
        pte = to_proba(predict_logits(model, ids["test"], tokenizer.pad_token_id), "multiclass")
        res = multiclass_report(h["test"]["y"], pte, h["labels"])

        extra = run_info(args, history, test_event=test_event)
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


def exp_transfer(args):
    print("=" * 70 + f"\n{args.model.upper()} - AKTARIM: Appen (8 ortak + ilgili, İngilizce) -> Türkçe ZERO-SHOT\n"
          + "=" * 70)
    t0 = time.time()
    en = shrink(load_multilabel("appen_common"), args.quick)
    tr = shrink(load_multilabel("turkish"), args.quick)   # varsayılan: 8 ortak + ilgili, Appen ile aynı sıra
    assert tr["labels"] == en["labels"], "Türkçe ve Appen ortak etiket sırası farklı"
    model, tokenizer, ids, (ids_tr_test,), history = fit(en, "multilabel", args, extra_tests=[tr["test"]["text"]])
    pad = tokenizer.pad_token_id
    thr = tune_thresholds(en["val"]["y"], to_proba(predict_logits(model, ids["val"], pad), "multilabel"))
    extra = run_info(args, history, trained_on="appen_common")
    n = len(en["train"]["text"])

    p_en = to_proba(predict_logits(model, ids["test"], pad), "multilabel")
    report_both(en["test"]["y"], p_en, en["labels"], thr, args.model, "appen_common", "", n, extra, args)
    p_tr = to_proba(predict_logits(model, ids_tr_test, pad), "multilabel")
    report_both(tr["test"]["y"], p_tr, tr["labels"], thr, args.model, "turkish", "zeroshot_from_appen_", n, extra,
                args, notes="eğitim: appen_common (İngilizce); hiç Türkçe örnek yok; eşik appen_common val'inde ayarlandı")
    save_model(model, tokenizer, Path(args.models_dir) / f"{args.model}_appen_common", en["labels"], thr)
    print(f"  süre: {(time.time() - t0) / 60:.1f} dk")


def exp_turkish(args):
    from_appen = args.init != "pretrained"
    name = f"{args.model}_from_appen" if from_appen else args.model
    init = args.init if from_appen else None
    if from_appen:
        folder = Path(init)
        weights = [f for f in ["model.safetensors", "model.safetensors.index.json", "pytorch_model.bin"]
                   if (folder / f).exists()]
        if not (folder / "config.json").exists() or not weights:
            raise SystemExit(f"--init klasörü eksik veya yok: {init} (config.json ve ağırlık dosyası gerekli; "
                             f"içindekiler: {sorted(p.name for p in folder.glob('*')) if folder.is_dir() else '-'})\n"
                             "Önce --exp transfer çalıştırın ya da modeli Drive'dan tam kopyalayın.")
    print("=" * 70 + f"\n{name.upper()} - TÜRKÇE öğrenme eğrisi (8 ortak + ilgili)"
          f"\nbaşlangıç: {init or CHECKPOINTS[args.model]}\n" + "=" * 70)
    tr = shrink(load_multilabel("turkish"), args.quick)
    sizes = TR_SIZES if args.tr_size == "all_sizes" else [None if args.tr_size == "all" else int(args.tr_size)]
    for n in sizes:
        tag = "all" if n is None else str(n)
        print(f"-- Türkçe train boyutu: {tag}")
        t0 = time.time()
        d = dict(tr, train=subsample(tr["train"], n))
        model, tokenizer, ids, _, history = fit(d, "multilabel", args, init=init, epochs=TR_EPOCHS[n],
                                                batch_size=TR_BATCH, patience=TR_PATIENCE)
        pad = tokenizer.pad_token_id
        thr = tune_thresholds(d["val"]["y"], to_proba(predict_logits(model, ids["val"], pad), "multilabel"))
        pte = to_proba(predict_logits(model, ids["test"], pad), "multilabel")
        extra = run_info(args, history, init=init or CHECKPOINTS[args.model], batch_size=TR_BATCH,
                         max_epochs=TR_EPOCHS[n], patience=TR_PATIENCE)
        report_both(d["test"]["y"], pte, d["labels"], thr, name, "turkish", f"tr_n{tag}_", len(d["train"]["text"]),
                    extra, args, notes=f"başlangıç: {init or CHECKPOINTS[args.model]}; eşik Türkçe val'inde ayarlandı")
        if n is None:   # tüm Türkçe veriyle eğitilen model uygulamada kullanılabilir
            save_model(model, tokenizer, Path(args.models_dir) / f"{name}_turkish", d["labels"], thr)
        print(f"    süre: {(time.time() - t0) / 60:.1f} dk")
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


EXPERIMENTS = {"appen": exp_appen, "humaid": exp_humaid, "transfer": exp_transfer, "turkish": exp_turkish}
XLMR_ONLY = {"transfer", "turkish"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CHECKPOINTS), default="distilbert")
    ap.add_argument("--exp", choices=list(EXPERIMENTS), default="appen")
    ap.add_argument("--test-event", choices=["all", "in_domain"] + EVENTS, default="all",
                    help="humaid: hepsi veya yalnızca bir ayar")
    ap.add_argument("--init", default="pretrained",
                    help="turkish: 'pretrained' veya İngilizceyle eğitilmiş model klasörü (models/xlmr_appen_common)")
    ap.add_argument("--tr-size", choices=["all_sizes", "100", "500", "all"], default="all_sizes",
                    help="turkish: hepsi veya yalnızca bir train boyutu")
    ap.add_argument("--epochs", type=int, default=4, help="İngilizce setlerde en fazla epoch (sabır 2)")
    ap.add_argument("--lr", type=float, default=None, help="varsayılan: DistilBERT 5e-5, XLM-R 2e-5")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="az veri + 1 epoch; sadece kod testi, sonuçları kullanmayın")
    ap.add_argument("--reports-dir", default=str(REPORTS))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    args = ap.parse_args()
    if args.lr is None:
        args.lr = DEFAULT_LR[args.model]
    if args.exp in XLMR_ONLY and args.model != "xlmr":
        ap.error(f"--exp {args.exp} yalnızca --model xlmr ile (DistilBERT Türkçe bilmiyor)")
    if args.quick and Path(args.reports_dir).resolve() == REPORTS.resolve():
        ap.error("--quick gerçek sonuçların üzerine yazmasın diye ayrı bir --reports-dir ve --models-dir ister")
    print(f"Cihaz: {DEVICE}  |  fp16: {USE_AMP}  |  model: {CHECKPOINTS[args.model]}  |  lr: {args.lr}")
    EXPERIMENTS[args.exp](args)


if __name__ == "__main__":
    main()
