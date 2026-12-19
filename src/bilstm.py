"""
Adım 4 - BiLSTM ve CNN-BiLSTM hibrit (PyTorch'ta sıfırdan).

Mimari (ikisinde de kelime vektörleri GloVe Twitter 200d ile başlar, eğitimde güncellenir; bkz. Adım 3b kararı):
    BiLSTM:
      kelime indisleri (64) -> Embedding (200) -> dropout
      -> çift yönlü LSTM (her yön 128) = kelimeyi soldaki VE sağdaki bağlamla birlikte okur
      -> zaman üzerinde max-pool (dolgu konumları hariç) -> (256) -> dropout -> Linear
    CNN-BiLSTM:
      kelime indisleri (64) -> Embedding (200) -> dropout
      -> Conv1d (128 filtre, kernel 3, uzunluk korunur) + ReLU = önce 3 kelimelik yerel kalıpları çıkarır
      -> çift yönlü LSTM (her yön 128) = bu kalıpların sırasını / bağlamını öğrenir
      -> max-pool (dolgu hariç) -> dropout -> Linear
    Çok etiketli (Appen): sigmoid. Tek etiketli (HumAID): softmax.

TextCNN ile adil karşılaştırma için aynı kalanlar: kelime dağarcığı, max_len 64, GloVe başlangıcı, tohum 42,
Adam lr 1e-3, batch 64, en fazla 20 epoch, sabır 3, en iyi epoch val'e göre (src/train_utils.py).
CNN kernel'i 3: ablasyonda k=2 daha iyi çıktı ama o skorlar TEST setinden; test'e bakıp seçim yapmamak için
literatürdeki yaygın değer (3) kullanıldı.

Çalıştırma (proje kökünden):
    python -m src.bilstm --model bilstm --exp appen
    python -m src.bilstm --model cnn_bilstm --exp appen
    python -m src.bilstm --model bilstm --exp humaid          # afet içi + birini dışarıda bırak (5 eğitim)
    python -m src.bilstm --model bilstm --exp appen --quick --emb random \
        --reports-dir deneme/reports --models-dir deneme/models   # hızlı kod testi (GloVe indirmez)

Sonuçlar "bilstm" / "cnn_bilstm" model adıyla kaydedilir; --emb random ile "_random" eki alır.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.data import EVENTS, ROOT, SEED, load_humaid, load_multilabel
from src.embeddings import GLOVE_DIM, glove_matrix
from src.evaluate import (REPORTS, multiclass_report, multilabel_report, print_report, save_results,
                          tune_thresholds)
from src.train_utils import DEVICE, MAX_LEN, PAD, Vocab, predict_proba, set_seed, train_model

HIDDEN = 128          # LSTM gizli boyutu (her yön)
CONV_FILTERS = 128    # CNN-BiLSTM'deki Conv1d filtre sayısı
CONV_KERNEL = 3


class BiLSTM(nn.Module):
    """use_cnn=True -> CNN-BiLSTM hibrit (LSTM'den önce bir Conv1d katmanı)."""

    def __init__(self, vocab_size, n_out, use_cnn=False, emb_dim=200, hidden=HIDDEN, conv_filters=CONV_FILTERS,
                 conv_kernel=CONV_KERNEL, emb_dropout=0.2, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.conv = nn.Conv1d(emb_dim, conv_filters, conv_kernel, padding=conv_kernel // 2) if use_cnn else None
        self.lstm = nn.LSTM(conv_filters if use_cnn else emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_out)

    def forward(self, x):                                           # x: (batch, uzunluk), dolgu sonda
        lengths = (x != PAD).sum(dim=1).clamp(min=1)                # gerçek kelime sayısı
        h = self.emb_dropout(self.embedding(x))                     # (batch, uzunluk, emb_dim)
        if self.conv is not None:                                   # tek sayılı kernel + padding: uzunluk korunur
            h = torch.relu(self.conv(h.transpose(1, 2))).transpose(1, 2)
        # Paketleme: LSTM dolgu (PAD) konumlarını okumaz; geri yöndeki LSTM gerçek son kelimeden başlar
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))  # (batch, uzunluk, 2*hidden)
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        out = out.masked_fill(~mask[:, :, None], float("-inf")).amax(dim=1)  # dolgu hariç max-pool
        return self.fc(self.dropout(out))                           # logit; sigmoid/softmax dışarıda


# ----------------------------------------------------------------------------
def model_name(args):
    return args.model + ("_random" if args.emb == "random" else "")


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


def fit(d, X, vocab, emb, task, args):
    set_seed(SEED)
    model = BiLSTM(len(vocab), len(d["labels"]), use_cnn=args.model == "cnn_bilstm", emb_dim=GLOVE_DIM)
    if emb is not None:
        with torch.no_grad():
            model.embedding.weight.copy_(torch.from_numpy(emb))
    return train_model(model, X["train"], d["train"]["y"], X["val"], d["val"]["y"], task,
                       epochs=2 if args.quick else args.epochs)


def describe(args):
    return {"arch": args.model, "hidden": HIDDEN, "emb": args.emb,
            **({"conv_filters": CONV_FILTERS, "conv_kernel": CONV_KERNEL} if args.model == "cnn_bilstm" else {})}


def exp_appen(args):
    name = model_name(args)
    print("=" * 70 + f"\n{name.upper()} - APPEN (34 etiket)\n" + "=" * 70)
    t0 = time.time()
    d = shrink(load_multilabel("appen"), args.quick)
    vocab, X, emb, coverage = encode_all(d, args)
    model, history = fit(d, X, vocab, emb, "multilabel", args)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  kelime dağarcığı: {len(vocab)}, parametre: {n_params:,}")

    thr = tune_thresholds(d["val"]["y"], predict_proba(model, X["val"], "multilabel"))
    pte = predict_proba(model, X["test"], "multilabel")
    extra = {**describe(args), "vocab": len(vocab), "n_params": n_params, "glove_coverage": coverage,
             "history": history}
    for setting, t in [("thr0.5", 0.5), ("tuned_thr", thr)]:
        res = multilabel_report(d["test"]["y"], pte, d["labels"], t)
        save_results(res, name, "appen", setting, n_train=len(d["train"]["text"]), probs=pte, extra=extra,
                     reports_dir=args.reports_dir)
        print_report(res, f"  appen / {setting}")

    # Uygulamada (Gradio) kullanmak için: ağırlıklar + kelime dağarcığı + eşikler birlikte
    Path(args.models_dir).mkdir(parents=True, exist_ok=True)
    path = Path(args.models_dir) / f"{name}_appen.pt"
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "itos": vocab.itos,
                "labels": d["labels"], "thresholds": thr.tolist(), "max_len": MAX_LEN, **describe(args)}, path)
    print(f"  model kaydedildi: {path}\n  süre: {time.time() - t0:.1f} sn")


def exp_humaid(args):
    name = model_name(args)
    print("=" * 70 + f"\n{name.upper()} - HUMAID (9 sınıf)\n" + "=" * 70)
    for test_event in [None] + EVENTS:
        setting = "in_domain" if test_event is None else f"loeo_{test_event}"
        print(f"-- {setting}")
        t0 = time.time()
        h = shrink(load_humaid(test_event), args.quick)
        vocab, X, emb, coverage = encode_all(h, args)
        model, history = fit(h, X, vocab, emb, "multiclass", args)
        pte = predict_proba(model, X["test"], "multiclass")
        res = multiclass_report(h["test"]["y"], pte, h["labels"])

        extra = {**describe(args), "test_event": test_event, "vocab": len(vocab), "glove_coverage": coverage,
                 "history": history}
        if test_event is None:  # LOEO ile aynı test seti üzerinde karşılaştırmak için afet bazlı skor
            ev = np.array(h["test"]["df"]["event"])
            extra["per_event_macro_f1"] = {
                e: multiclass_report(h["test"]["y"][ev == e], pte[ev == e], h["labels"])["macro_f1"] for e in EVENTS}
        save_results(res, name, "humaid", setting, n_train=len(h["train"]["text"]), probs=pte, extra=extra,
                     reports_dir=args.reports_dir)
        print_report(res, f"  humaid / {setting}")
        if test_event is None:
            print("    afet bazlı macro-F1:", {k: round(v, 4) for k, v in extra["per_event_macro_f1"].items()})
        print(f"    süre: {time.time() - t0:.1f} sn")


EXPERIMENTS = {"appen": exp_appen, "humaid": exp_humaid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["bilstm", "cnn_bilstm"], required=True)
    ap.add_argument("--exp", choices=list(EXPERIMENTS) + ["all"], default="appen")
    ap.add_argument("--emb", choices=["glove", "random"], default="glove",
                    help="kelime vektörlerinin başlangıcı (karar: glove; random yalnızca test/karşılaştırma için)")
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
