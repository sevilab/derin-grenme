"""
Adım 3 - Kendi TextCNN ağımız (PyTorch'ta sıfırdan; hazır model yok).

Mimari:
    kelime indisleri (64)
      -> Embedding (200 boyut; rastgele veya GloVe ile başlar, eğitimde güncellenir) -> dropout
      -> paralel 4 Conv1d: kernel 2, 3, 4, 5 (her biri 100 filtre)  = 2-5 kelimelik kalıpları yakalar
      -> ReLU -> zaman üzerinde max-pool (her filtrenin en güçlü tepkisi)
      -> birleştir (400) -> dropout -> Linear -> etiket başına bir çıkış
    Çok etiketli (Appen): sigmoid. Tek etiketli (HumAID): softmax.

Çalıştırma (proje kökünden):
    python -m src.textcnn                  # tüm deneyler
    python -m src.textcnn --exp appen      # sadece biri: appen | ablation | humaid
    python -m src.textcnn --exp appen --emb glove   # kelime vektörleri GloVe Twitter ile başlar
    python -m src.textcnn --quick --reports-dir deneme/reports --models-dir deneme/models   # hızlı kod testi

Deneyler:
    appen    : 34 etiket; eşik 0.5 ve val'de ayarlanmış eşik. Model models/textcnn_appen.pt olarak kaydedilir.
    ablation : tek kernel (2, 3, 4 veya 5) ile çoklu kernel (2,3,4,5). Toplam filtre sayısı hepsinde 400,
               yani fark filtre sayısından gelmez. 3 tohumun ortalaması -> reports/textcnn_ablation.csv
    humaid   : afet içi + birini dışarıda bırak (taban modelle aynı düzen)

--emb glove sonuçları "textcnn_glove" adıyla kaydedilir, rastgele başlayan modelin sonuçları korunur.
İki ayarda tohum, katmanlar ve eğitim aynıdır; yalnızca Embedding'in başlangıç değerleri değişir.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data import EVENTS, ROOT, SEED, load_humaid, load_multilabel
from src.embeddings import GLOVE_DIM, glove_matrix
from src.evaluate import (REPORTS, multiclass_report, multilabel_report, print_report, save_results,
                          tune_thresholds)
from src.train_utils import DEVICE, MAX_LEN, PAD, Vocab, predict_proba, set_seed, train_model

MODELS = {"random": "textcnn", "glove": "textcnn_glove"}   # --emb -> sonuçlardaki model adı
KERNELS = (2, 3, 4, 5)
TOTAL_FILTERS = 400
ABLATION_SEEDS = [42, 43, 44]


class TextCNN(nn.Module):
    def __init__(self, vocab_size, n_out, kernels=KERNELS, total_filters=TOTAL_FILTERS, emb_dim=200,
                 emb_dropout=0.2, dropout=0.5):
        super().__init__()
        n_filters = total_filters // len(kernels)
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, n_filters, k) for k in kernels])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(kernels), n_out)

    def forward(self, x):                                           # x: (batch, uzunluk)
        e = self.emb_dropout(self.embedding(x)).transpose(1, 2)     # (batch, emb_dim, uzunluk)
        pooled = [torch.relu(conv(e)).amax(dim=2) for conv in self.convs]  # her biri (batch, n_filters)
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))      # logit; sigmoid/softmax dışarıda


# ----------------------------------------------------------------------------
def shrink(d, quick):
    """--quick: kodun çalıştığını denemek için az veri."""
    if quick:
        for s, n in [("train", 1500), ("val", 400)]:
            idx = np.random.RandomState(SEED).permutation(len(d[s]["text"]))[:n]
            d[s] = {"text": [d[s]["text"][i] for i in idx], "y": d[s]["y"][idx],
                    "df": d[s]["df"].iloc[idx].reset_index(drop=True)}
    return d


def encode_all(d, args):
    """Dönüş: (kelime dağarcığı, indisler, GloVe matrisi veya None, GloVe kapsaması veya None)"""
    vocab = Vocab.build(d["train"]["text"])
    X = {s: vocab.encode(d[s]["text"]) for s in ["train", "val", "test"]}
    if args.emb == "random":
        return vocab, X, None, None
    emb, coverage = glove_matrix(vocab.itos, vocab.counts)
    print(f"  GloVe kapsaması: kelime dağarcığının %{100 * coverage['vocab']:.1f}'i, "
          f"train'deki geçişlerin %{100 * coverage['tokens']:.1f}'i")
    return vocab, X, emb, coverage


def fit(d, X, vocab, emb, task, args, kernels=KERNELS, seed=SEED, verbose=True):
    set_seed(seed)
    model = TextCNN(len(vocab), len(d["labels"]), kernels=kernels, emb_dim=GLOVE_DIM)
    if emb is not None:     # model kurulduktan sonra: diğer katmanların başlangıcı iki ayarda da aynı kalır
        with torch.no_grad():
            model.embedding.weight.copy_(torch.from_numpy(emb))
    return train_model(model, X["train"], d["train"]["y"], X["val"], d["val"]["y"], task,
                       epochs=2 if args.quick else args.epochs, verbose=verbose)


def exp_appen(args):
    print("=" * 70 + f"\n{MODELS[args.emb].upper()} - APPEN (34 etiket)\n" + "=" * 70)
    t0 = time.time()
    d = shrink(load_multilabel("appen"), args.quick)
    vocab, X, emb, coverage = encode_all(d, args)
    model, history = fit(d, X, vocab, emb, "multilabel", args)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  kelime dağarcığı: {len(vocab)}, parametre: {n_params:,}")

    thr = tune_thresholds(d["val"]["y"], predict_proba(model, X["val"], "multilabel"))
    pte = predict_proba(model, X["test"], "multilabel")
    extra = {"kernels": KERNELS, "total_filters": TOTAL_FILTERS, "vocab": len(vocab), "n_params": n_params,
             "emb": args.emb, "glove_coverage": coverage, "history": history}
    for setting, t in [("thr0.5", 0.5), ("tuned_thr", thr)]:
        res = multilabel_report(d["test"]["y"], pte, d["labels"], t)
        save_results(res, MODELS[args.emb], "appen", setting, n_train=len(d["train"]["text"]), probs=pte, extra=extra,
                     reports_dir=args.reports_dir)
        print_report(res, f"  appen / {setting}")

    # Uygulamada (Gradio) kullanmak için: ağırlıklar + kelime dağarcığı + eşikler birlikte
    Path(args.models_dir).mkdir(parents=True, exist_ok=True)
    path = Path(args.models_dir) / f"{MODELS[args.emb]}_appen.pt"
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "itos": vocab.itos,
                "labels": d["labels"], "thresholds": thr.tolist(), "kernels": list(KERNELS),
                "total_filters": TOTAL_FILTERS, "max_len": MAX_LEN}, path)
    print(f"  model kaydedildi: {path}\n  süre: {time.time() - t0:.1f} sn")


def exp_ablation(args):
    print("=" * 70 + "\nABLASYON - APPEN: tek kernel / çoklu kernel (toplam 400 filtre)\n" + "=" * 70)
    d = shrink(load_multilabel("appen"), args.quick)
    vocab, X, emb, _ = encode_all(d, args)
    rows = []
    for kernels in [(2,), (3,), (4,), (5,), KERNELS]:
        name = "+".join(map(str, kernels))
        for seed in ABLATION_SEEDS[:1] if args.quick else ABLATION_SEEDS:
            model, history = fit(d, X, vocab, emb, "multilabel", args, kernels=kernels, seed=seed, verbose=False)
            thr = tune_thresholds(d["val"]["y"], predict_proba(model, X["val"], "multilabel"))
            res = multilabel_report(d["test"]["y"], predict_proba(model, X["test"], "multilabel"), d["labels"], thr)
            rows.append({"kernel": name, "seed": seed, "micro_f1": res["micro_f1"], "macro_f1": res["macro_f1"],
                         "macro_roc_auc": res["macro_roc_auc"], "n_epochs": len(history)})
            print_report(res, f"  kernel {name} / tohum {seed}")

    df = pd.DataFrame(rows)
    Path(args.reports_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.reports_dir) / f"{MODELS[args.emb]}_ablation.csv", index=False, float_format="%.4f")
    print("\n  Tohumlar üzerinden ortalama ve standart sapma (test, ayarlı eşik):")
    print(df.groupby("kernel", sort=False)[["micro_f1", "macro_f1"]].agg(["mean", "std"]).round(4).to_string())


def exp_humaid(args):
    print("=" * 70 + f"\n{MODELS[args.emb].upper()} - HUMAID (9 sınıf)\n" + "=" * 70)
    for test_event in [None] + EVENTS:
        setting = "in_domain" if test_event is None else f"loeo_{test_event}"
        print(f"-- {setting}")
        t0 = time.time()
        h = shrink(load_humaid(test_event), args.quick)
        vocab, X, emb, coverage = encode_all(h, args)
        model, history = fit(h, X, vocab, emb, "multiclass", args)
        pte = predict_proba(model, X["test"], "multiclass")
        res = multiclass_report(h["test"]["y"], pte, h["labels"])

        extra = {"test_event": test_event, "vocab": len(vocab), "emb": args.emb,
                 "glove_coverage": coverage, "history": history}
        if test_event is None:  # LOEO ile aynı test seti üzerinde karşılaştırmak için afet bazlı skor
            ev = np.array(h["test"]["df"]["event"])
            extra["per_event_macro_f1"] = {
                e: multiclass_report(h["test"]["y"][ev == e], pte[ev == e], h["labels"])["macro_f1"] for e in EVENTS}
        save_results(res, MODELS[args.emb], "humaid", setting, n_train=len(h["train"]["text"]), probs=pte, extra=extra,
                     reports_dir=args.reports_dir)
        print_report(res, f"  humaid / {setting}")
        if test_event is None:
            print("    afet bazlı macro-F1:", {k: round(v, 4) for k, v in extra["per_event_macro_f1"].items()})
        print(f"    süre: {time.time() - t0:.1f} sn")


EXPERIMENTS = {"appen": exp_appen, "ablation": exp_ablation, "humaid": exp_humaid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPERIMENTS) + ["all"], default="all")
    ap.add_argument("--emb", choices=list(MODELS), default="random",
                    help="kelime vektörlerinin başlangıcı: rastgele veya GloVe Twitter")
    ap.add_argument("--epochs", type=int, default=20, help="en fazla epoch (erken durdurma var)")
    ap.add_argument("--quick", action="store_true", help="az veri + 2 epoch; sadece kod testi, sonuçları kullanmayın")
    ap.add_argument("--reports-dir", default=str(REPORTS))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    args = ap.parse_args()
    if args.quick and Path(args.reports_dir).resolve() == REPORTS.resolve():
        ap.error("--quick gerçek sonuçların üzerine yazmasın diye ayrı bir --reports-dir ve --models-dir ister")
    print(f"Cihaz: {DEVICE}")
    for name, fn in EXPERIMENTS.items():
        if args.exp in ("all", name):
            fn(args)


if __name__ == "__main__":
    main()
