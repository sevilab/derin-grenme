"""
Afet Mesajları Projesi - Adım 1: Veri hazırlığı
------------------------------------------------
Girdi : data/raw/        (download_data.py çıktısı)
Çıktı : data/processed/  (modellere hazır train/val/test dosyaları)

Çalıştırma:
    pip install pandas scikit-learn iterative-stratification
    python prepare_data.py

Üretilen dosyalar:
    data/processed/appen/{train,val,test}.csv          -> 34 İngilizce çok-etiketli yardım etiketi
    data/processed/appen_common/{train,val,test}.csv   -> Appen, Türkçe ile ORTAK 8 sınıf + 'ilgili'
    data/processed/humaid/{olay}/{train,val,test}.csv  -> 9 sınıflı tek-etiketli (olay: earthquake/fire/flood/hurricane)
    data/processed/turkish/{train,val,test}.csv        -> Türkçe: 10 orijinal + 8 ortak sınıf + 'ilgili'
    data/processed/labels.json                         -> tüm etiket listeleri ve eşlemeler
    data/processed/summary.txt                         -> özet istatistikler (rapora girecek)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

SEED = 42
LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


# ----------------------------------------------------------------------------
# Ortak metin temizleme
# ----------------------------------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
USER_RE = re.compile(r"@\w+")
# Türk telefon numaraları: 05xx xxx xx xx, 5xxxxxxxxx, +90 ..., 0 3xx ... (sabit hat)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\s?90[\s\-]*)?(?:0[\s\-]*)?\(?[2-5]\d{2}\)?(?:[\s\-.]*\d){7}(?!\d)")
# Yedek kural: harfe yapışık / eksik yazılmış numaralar için 9+ haneli her rakam dizisi
LONG_DIGITS_RE = re.compile(r"\+?\d(?:[\s\-.]?\d){8,}")
MASK_RUN_RE =re.compile(r"(\[MASK\]\s*)+")
SPACE_RE = re.compile(r"\s+")


def clean_en(text: str) -> str:
    text = str(text)
    text = URL_RE.sub(" URL ", text)
    text = USER_RE.sub(" @USER ", text)
    text = re.sub(r"^RT\s+", "", text)
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return SPACE_RE.sub(" ", text).strip()


def clean_tr(text: str) -> str:
    text = str(text)
    text = URL_RE.sub(" [URL] ", text)
    text = PHONE_RE.sub(" [TEL] ", text)          # kişisel veri maskeleme
    text = LONG_DIGITS_RE.sub(" [TEL] ", text)
    text = MASK_RUN_RE.sub(" [MASK] ", text)       # art arda gelen isim maskelerini tek maskeye indir
    text = USER_RE.sub(" @USER ", text)
    text = text.replace("&amp;", "&")
    return SPACE_RE.sub(" ", text).strip()


# ----------------------------------------------------------------------------
# Ortak yardım sınıfları (bulunmamış nokta: İngilizce -> Türkçe aktarım)
# ----------------------------------------------------------------------------
COMMON = ["arama_kurtarma", "barinma", "gida", "su", "giysi", "saglik", "elektrik", "ulasim"]

APPEN_TO_COMMON = {
    "arama_kurtarma": ["search_and_rescue"],
    "barinma": ["shelter"],
    "gida": ["food"],
    "su": ["water"],
    "giysi": ["clothing"],
    "saglik": ["medical_help", "medical_products"],
    "elektrik": ["electricity"],
    "ulasim": ["transport"],
}

TR_NATIVE = {  # ham etiket -> sütun adı
    "Enkaz Kaldirma": "enkaz_kaldirma",
    "Arama Ekipmani": "arama_ekipmani",
    "Barınma": "barinma_tr",
    "Isinma": "isinma",
    "Yemek": "yemek",
    "Su": "su_tr",
    "Giysi": "giysi_tr",
    "Saglik": "saglik_tr",
    "Elektrik Kaynagi": "elektrik_kaynagi",
    "Lojistik": "lojistik",
}
TR_DROP = {"Tuvalet", "Cenaze"}  # çok az örnek (33 ve 16)

TR_TO_COMMON = {
    "arama_kurtarma": ["Enkaz Kaldirma", "Arama Ekipmani"],
    "barinma": ["Barınma", "Isinma"],
    "gida": ["Yemek"],
    "su": ["Su"],
    "giysi": ["Giysi"],
    "saglik": ["Saglik"],
    "elektrik": ["Elektrik Kaynagi"],
    "ulasim": ["Lojistik"],
}


def label_stats(df, cols, title):
    log(f"  {title} etiket sayıları:")
    counts = df[cols].sum().sort_values(ascending=False)
    for c, v in counts.items():
        log(f"    {c:<25}{int(v):>7}")


# ----------------------------------------------------------------------------
# 1) Appen
# ----------------------------------------------------------------------------
def prepare_appen(raw, out):
    log("=" * 70 + "\n1) APPEN\n" + "=" * 70)
    splits = {"train": "train", "validation": "val", "test": "test"}
    dfs = {}
    for src, dst in splits.items():
        d = pd.read_csv(raw / "appen" / f"{src}.csv", low_memory=False)
        dfs[dst] = d
        log(f"  ham {dst}: {len(d)}")

    meta = {"split", "message", "original", "genre"}
    all_labels = [c for c in dfs["train"].columns if c not in meta]
    # PII, child_alone: hiç pozitif örnek yok
    # offer: 119 pozitif örneğin tamamı test setinde, train'de hiç yok -> öğrenilemez
    drop_labels = ["PII", "child_alone", "offer"]
    labels = [c for c in all_labels if c not in drop_labels]

    seen_eval = set()
    for name in ["test", "val", "train"]:  # önce test/val, sonra train: sızıntıyı train'den temizle
        d = dfs[name].copy()
        d = d.dropna(subset=["message"])
        d["text"] = d["message"].map(clean_en)
        d = d[d["text"].str.len() > 0]
        d = d.drop_duplicates(subset="text")
        before = len(d)
        d = d[~d["text"].str.lower().isin(seen_eval)]
        if name != "train":
            seen_eval |= set(d["text"].str.lower())
        else:
            log(f"  train'den val/test ile çakışan {before - len(d)} mesaj çıkarıldı")
        d["related"] = d["related"].replace(2, 1)
        d[labels] = d[labels].astype(int).clip(0, 1)
        dfs[name] = d[["text", "genre"] + labels].reset_index(drop=True)

    (out / "appen").mkdir(parents=True, exist_ok=True)
    for name, d in dfs.items():
        d.to_csv(out / "appen" / f"{name}.csv", index=False)
        log(f"  temiz {name}: {len(d)}")
    label_stats(dfs["train"], labels, "train")

    # Ortak sınıflara eşlenmiş Appen
    (out / "appen_common").mkdir(parents=True, exist_ok=True)
    for name, d in dfs.items():
        c = pd.DataFrame({"text": d["text"]})
        for k, srcs in APPEN_TO_COMMON.items():
            c[k] = d[srcs].max(axis=1)
        c["ilgili"] = d["related"]
        c.to_csv(out / "appen_common" / f"{name}.csv", index=False)
    label_stats(pd.read_csv(out / "appen_common" / "train.csv"), COMMON + ["ilgili"], "appen_common train")
    return labels


# ----------------------------------------------------------------------------
# 2) HumAID
# ----------------------------------------------------------------------------
def prepare_humaid(raw, out):
    log("=" * 70 + "\n2) HUMAID\n" + "=" * 70)
    drop_cls = {"missing_or_found_people", "dont_know_cant_judge"}
    classes = set()
    for ev in ["earthquake", "fire", "flood", "hurricane"]:
        for src, dst in {"train": "train", "dev": "val", "test": "test"}.items():
            d = pd.read_csv(raw / "humaid" / ev / f"{src}.csv")
            d = d[~d["class_label"].isin(drop_cls)].dropna(subset=["tweet_text"])
            d["text"] = d["tweet_text"].map(clean_en)
            d = d.drop_duplicates(subset="text")
            d = d.rename(columns={"class_label": "label"})[["text", "label"]]
            classes |= set(d["label"])
            (out / "humaid" / ev).mkdir(parents=True, exist_ok=True)
            d.to_csv(out / "humaid" / ev / f"{dst}.csv", index=False)
            log(f"  {ev:<11}{dst:<6}{len(d):>7}")
    classes = sorted(classes)
    log(f"  sınıflar ({len(classes)}): {classes}")
    return classes


# ----------------------------------------------------------------------------
# 3) Türkçe deprem-ml
# ----------------------------------------------------------------------------
def parse_tr_labels(s):
    # CSV'de liste numpy formatında yazılmış: "['Barınma' 'Isinma']" -> ['Barınma', 'Isinma']
    return re.findall(r"'([^']+)'", str(s))


def parse_conf(s):
    return [float(x) for x in re.findall(r"\d*\.\d+|\d+", str(s))]


def prepare_turkish(raw, out):
    log("=" * 70 + "\n3) TÜRKÇE DEPREM-ML\n" + "=" * 70)
    d = pd.read_csv(raw / "deprem_intent_tr" / "train.csv")
    log(f"  ham: {len(d)}")
    d["labels"] = d["label"].map(parse_tr_labels)
    d["min_conf"] = d["label_confidence"].map(lambda s: min(parse_conf(s) or [0]))

    mobile_re_b = r"(?<!\d)(?:\+?90\s?)?0?\s?5\d{2}\s?\d{3}\s?\d{2}\s?\d{2}(?!\d)"
    phones_before = d["image_url"].astype(str).str.contains(mobile_re_b).sum()
    d["text"] = d["image_url"].map(clean_tr)
    mobile_re = r"(?<!\d)(?:\+?90\s?)?0?\s?5\d{2}\s?\d{3}\s?\d{2}\s?\d{2}(?!\d)"
    phones_after = d["text"].str.contains(mobile_re).sum()
    log(f"  telefon numarası içeren mesaj: {phones_before} -> maskeleme sonrası {phones_after}")

    # Etiket temizliği
    d["labels"] = d["labels"].map(lambda l: [x for x in l if x not in TR_DROP])
    d["labels"] = d["labels"].map(lambda l: [x for x in l if x != "Alakasiz"] if len(l) > 1 else l)
    n0 = len(d)
    d = d[d["labels"].str.len() > 0]
    log(f"  sadece Tuvalet/Cenaze etiketli {n0 - len(d)} mesaj çıkarıldı")
    n0 = len(d)
    d = d.drop_duplicates(subset="text")
    log(f"  tekrar eden {n0 - len(d)} mesaj çıkarıldı -> {len(d)} mesaj")

    # Orijinal 10 etiket
    for raw_name, col in TR_NATIVE.items():
        d[col] = d["labels"].map(lambda l, r=raw_name: int(r in l))
    # Ortak 8 sınıf + ilgili
    for k, srcs in TR_TO_COMMON.items():
        d[k] = d["labels"].map(lambda l, s=srcs: int(any(x in l for x in s)))
    d["ilgili"] = (~d["labels"].map(lambda l: l == ["Alakasiz"])).astype(int)

    native_cols = list(TR_NATIVE.values())
    keep = ["text"] + native_cols + COMMON + ["ilgili", "min_conf"]
    d = d[keep].reset_index(drop=True)

    # Bölme: test yalnızca etiket güveni 1.0 olan mesajlardan (daha temiz değerlendirme)
    strat_cols = native_cols + ["ilgili"]
    n_total = len(d)
    n_test = n_val = int(round(0.15 * n_total))

    hi = d[d["min_conf"] >= 0.999].reset_index(drop=True)
    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=n_test, random_state=SEED)
    rest_idx, test_idx = next(msss.split(hi["text"], hi[strat_cols].values))
    test = hi.iloc[test_idx]
    rest = pd.concat([hi.iloc[rest_idx], d[d["min_conf"] < 0.999]]).reset_index(drop=True)

    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=SEED)
    tr_idx, val_idx = next(msss.split(rest["text"], rest[strat_cols].values))
    parts = {"train": rest.iloc[tr_idx], "val": rest.iloc[val_idx], "test": test}

    (out / "turkish").mkdir(parents=True, exist_ok=True)
    for name, p in parts.items():
        p.to_csv(out / "turkish" / f"{name}.csv", index=False)
        log(f"  {name}: {len(p)}  (güven<1.0 olan: {(p['min_conf'] < 0.999).sum()})")
    label_stats(pd.concat(parts.values()), native_cols + COMMON + ["ilgili"], "tüm Türkçe")
    return native_cols


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    appen_labels = prepare_appen(raw, out)
    humaid_classes = prepare_humaid(raw, out)
    tr_native = prepare_turkish(raw, out)

    labels = {
        "appen": appen_labels,
        "common": COMMON,
        "humaid": humaid_classes,
        "turkish_native": tr_native,
        "appen_to_common": APPEN_TO_COMMON,
        "turkish_to_common": TR_TO_COMMON,
    }
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(LOG), encoding="utf-8")
    print(f"\nBitti. Çıktılar: {out.resolve()}")


if __name__ == "__main__":
    main()
