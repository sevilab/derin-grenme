"""
Uygulamadaki karşılaştırma paneli için taban modeli (TF-IDF + LR) eğitip kaydeder.

Model: Türkçe train'in tamamıyla eğitilmiş TF-IDF + LR (8 ortak sınıf + ilgili); taban model deneyindeki
`turkish / tr_nall` ayarının aynısı (aynı öznitelikler, C val'de seçilir, eşikler val'de ayarlanır). Uygulamadaki
XLM-R da Türkçe train'in tamamıyla ince ayarlandığı için karşılaştırma aynı veriyle yapılmış olur.
Sonuçlar reports/ altına YAZILMAZ (taban modelin sonuçları src.baseline_tfidf ile zaten kayıtlı).

Çalıştırma (proje kökünden, yerelde ~10 sn):
    python -m src.save_tfidf_app
Çıktı: models/tfidf_turkish/model.joblib
"""
import json

import joblib
import numpy as np

from src.baseline_tfidf import Features, select_C_multilabel
from src.data import SEED, load_multilabel
from src.evaluate import ROOT, multilabel_report

OUT = ROOT / "models" / "tfidf_turkish"


def main():
    np.random.seed(SEED)
    tr = load_multilabel("turkish")
    feats = Features("tr")
    Xtr = feats.fit_transform(tr["train"]["text"])
    Xva, Xte = feats.transform(tr["val"]["text"]), feats.transform(tr["test"]["text"])
    C, clf, _, thr = select_C_multilabel(Xtr, tr["train"]["y"], Xva, tr["val"]["y"], tr["labels"])
    res = multilabel_report(tr["test"]["y"], clf.predict_proba(Xte), tr["labels"], thr)
    print(f"C={C} | Türkçe test (ayarlı eşik): mikro-F1={res['micro_f1']:.4f} makro-F1={res['macro_f1']:.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": feats, "clf": clf, "labels": tr["labels"], "thresholds": np.asarray(thr).tolist(),
                 "C": C}, OUT / "model.joblib")
    (OUT / "info.json").write_text(json.dumps({"C": C, "test_micro_f1": res["micro_f1"],
                                               "test_macro_f1": res["macro_f1"]}, indent=2), encoding="utf-8")
    print(f"Kaydedildi: {OUT / 'model.joblib'}")


if __name__ == "__main__":
    main()
