"""
Ortak veri yükleyiciler: tüm modeller (TF-IDF, TextCNN, BiLSTM, BERT, XLM-R) veriyi buradan okur.

Kullanım:
    from src.data import load_multilabel, load_humaid
    d = load_multilabel("appen")            # d["train"]["text"], d["train"]["y"], d["labels"]
    h = load_humaid(test_event="fire")      # birini dışarıda bırak: 3 afetle eğit, fire'da test et
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

SEED = 42
EVENTS = ["earthquake", "fire", "flood", "hurricane"]
COMMON = ["arama_kurtarma", "barinma", "gida", "su", "giysi", "saglik", "elektrik", "ulasim"]
COMMON_PLUS = COMMON + ["ilgili"]
TR_NATIVE = ["enkaz_kaldirma", "arama_ekipmani", "barinma_tr", "isinma", "yemek", "su_tr",
             "giysi_tr", "saglik_tr", "elektrik_kaynagi", "lojistik"]
NON_LABEL_COLS = {"text", "genre", "min_conf"}


def _read(path):
    # keep_default_na=False: "NA", "null" gibi mesajlar NaN'a dönüşmesin
    df = pd.read_csv(path, keep_default_na=False, low_memory=False)
    df["text"] = df["text"].astype(str)
    return df


def load_multilabel(dataset, labels=None, root=PROCESSED):
    """Çok etiketli setler: 'appen', 'appen_common', 'turkish'.

    labels verilmezse: appen -> 34 etiket, appen_common -> 8 ortak + ilgili,
    turkish -> 8 ortak + ilgili (İngilizce->Türkçe aktarımla karşılaştırılabilir olsun diye).
    Türkçe orijinal 10 etiket için labels=TR_NATIVE verin.
    """
    out = {}
    for split in ["train", "val", "test"]:
        df = _read(Path(root) / dataset / f"{split}.csv")
        if labels is None:
            labels = COMMON_PLUS if dataset in ("appen_common", "turkish") else \
                [c for c in df.columns if c not in NON_LABEL_COLS]
        out[split] = {"text": df["text"].tolist(),
                      "y": df[labels].to_numpy(dtype=np.int64),
                      "df": df}
    out["labels"] = list(labels)
    return out


def subsample(split, n, seed=SEED):
    """Öğrenme eğrisi için train'den n örnek seç (n=None -> hepsi)."""
    if n is None or n >= len(split["text"]):
        return split
    idx = np.random.RandomState(seed).choice(len(split["text"]), size=n, replace=False)
    idx.sort()
    return {"text": [split["text"][i] for i in idx],
            "y": split["y"][idx],
            "df": split["df"].iloc[idx].reset_index(drop=True)}


def load_humaid(test_event=None, root=PROCESSED):
    """HumAID, 9 sınıf tek etiketli.

    test_event=None        -> afet içi: 4 afetin train'leri birleşik, test = 4 afetin test'i (event sütunuyla).
    test_event="fire" vb.  -> birini dışarıda bırak: diğer 3 afetin train/val'i ile eğit,
                              dışarıda bırakılan afetin test'inde değerlendir.
    y tamsayı sınıf indisi; sınıf sırası labels.json ile aynı (alfabetik).
    """
    root = Path(root)
    classes = sorted(pd.concat(_read(root / "humaid" / ev / "train.csv") for ev in EVENTS)["label"].unique())
    cls2id = {c: i for i, c in enumerate(classes)}

    def get(split, events):
        parts = []
        for ev in events:
            d = _read(root / "humaid" / ev / f"{split}.csv")
            d["event"] = ev
            parts.append(d)
        df = pd.concat(parts, ignore_index=True)
        return {"text": df["text"].tolist(),
                "y": df["label"].map(cls2id).to_numpy(dtype=np.int64),
                "df": df}

    train_events = EVENTS if test_event is None else [e for e in EVENTS if e != test_event]
    test_events = EVENTS if test_event is None else [test_event]
    return {"train": get("train", train_events),
            "val": get("val", train_events),
            "test": get("test", test_events),
            "labels": classes}
