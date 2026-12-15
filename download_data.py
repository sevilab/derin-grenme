"""
Afet Mesajları Projesi - Adım 0: Veri indirme
---------------------------------------------
Hugging Face'ten 4 veri setini indirir ve data/raw/ altına CSV olarak yazar.
Setlerin hepsi herkese açık; Hugging Face hesabı / token gerekmez.

Çalıştırma:
    pip install -r requirements.txt
    python download_data.py            # var olan dosyaları atlar
    python download_data.py --force    # hepsini yeniden indirir

Üretilen dosyalar:
    data/raw/appen/{train,validation,test}.csv                   <- community-datasets/disaster_response_messages
    data/raw/humaid/{earthquake,fire,flood,hurricane}/{train,dev,test}.csv  <- QCRI/HumAID-event-type
    data/raw/deprem_intent_tr/train.csv                          <- deprem-private/intent_train_v13_anonymized
    data/raw/crisisbench_humanitarian/{train,dev,test}.csv       <- QCRI/CrisisBench-all-lang (ana deneylerde kullanılmıyor)

Sonraki adım: python prepare_data.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

APPEN = "community-datasets/disaster_response_messages"
HUMAID = "QCRI/HumAID-event-type"
CRISISBENCH = "QCRI/CrisisBench-all-lang"
TURKISH = "deprem-private/intent_train_v13_anonymized"
TURKISH_FILE = "data/train-00000-of-00001-9ed7e0e7781e4925.parquet"
EVENTS = ["earthquake", "fire", "flood", "hurricane"]


def fetch(repo, filename):
    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")


def read_json_array(path):
    # Tweet ID'leri çok büyük tamsayı: pandas.read_json bunları float'a çevirip bozabilir -> json modülüyle oku
    with open(path, encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))
    for col in ("tweet_id", "id"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


def save(df, path, force):
    path = Path(path)
    if path.exists() and not force:
        print(f"  atlandı (zaten var): {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  {path}  ({len(df)} satır)")


def skip_all(paths, force):
    """Hepsi zaten varsa indirmeye hiç gerek yok."""
    return not force and all(Path(p).exists() for p in paths)


def download_appen(raw, force):
    print("1) Appen Disaster Response Messages")
    outs = {s: raw / "appen" / f"{s}.csv" for s in ["train", "validation", "test"]}
    if skip_all(outs.values(), force):
        print("  atlandı (zaten var)")
        return
    for split, out in outs.items():
        df = pd.read_parquet(fetch(APPEN, f"data/{split}-00000-of-00001.parquet"))
        save(df, out, force)


def download_humaid(raw, force):
    print("2) HumAID (afet türlerine göre)")
    for ev in EVENTS:
        for split in ["train", "dev", "test"]:
            out = raw / "humaid" / ev / f"{split}.csv"
            if out.exists() and not force:
                print(f"  atlandı (zaten var): {out}")
                continue
            save(read_json_array(fetch(HUMAID, f"{ev}/{split}.json")), out, force)


def download_turkish(raw, force):
    print("3) Türkçe deprem-ml intent (2023 Kahramanmaraş)")
    out = raw / "deprem_intent_tr" / "train.csv"
    if skip_all([out], force):
        print("  atlandı (zaten var)")
        return
    df = pd.read_parquet(fetch(TURKISH, TURKISH_FILE))
    # Not: mesaj metni 'image_url' sütununda. 'label' bir liste; CSV'ye "['Barınma' 'Isinma']" biçiminde yazılır,
    # prepare_data.py bunu regex ile ayrıştırır.
    save(df, out, force)


def download_crisisbench(raw, force):
    print("4) CrisisBench humanitarian (incelendi, ana deneylerde kullanılmıyor)")
    for split in ["train", "dev", "test"]:
        out = raw / "crisisbench_humanitarian" / f"{split}.csv"
        if out.exists() and not force:
            print(f"  atlandı (zaten var): {out}")
            continue
        save(read_json_array(fetch(CRISISBENCH, f"humanitarian/{split}.json")), out, force)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--force", action="store_true", help="var olan dosyaların üzerine yaz")
    ap.add_argument("--skip-crisisbench", action="store_true", help="CrisisBench'i indirme (~27 MB)")
    args = ap.parse_args()
    raw = Path(args.out)

    download_appen(raw, args.force)
    download_humaid(raw, args.force)
    download_turkish(raw, args.force)
    if not args.skip_crisisbench:
        download_crisisbench(raw, args.force)
    print(f"\nBitti. Ham veriler: {raw.resolve()}\nSonraki adım: python prepare_data.py")


if __name__ == "__main__":
    main()
