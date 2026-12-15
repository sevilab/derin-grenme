"""
Adım 2 - Taban model: TF-IDF + Lojistik Regresyon (derin öğrenme DEĞİL, karşılaştırma için).

Çalıştırma (proje kökünden):
    python -m src.baseline_tfidf                 # tüm deneyler
    python -m src.baseline_tfidf --exp appen     # sadece biri: appen | transfer | turkish | humaid

Deneyler:
    appen    : Appen 34 etiket, çok etiketli. Eşik 0.5 ve val'de ayarlanmış eşik.
    transfer : Appen (8 ortak sınıf + ilgili) ile eğit -> Appen testi ve Türkçe test (zero-shot).
               Sözcük tabanlı model diller arası aktarım yapamaz; XLM-R'ın aşması gereken alt sınır.
    turkish  : Türkçe içi (8 ortak + ilgili), train boyutu 100 / 500 / tümü -> XLM-R öğrenme eğrisiyle karşılaştırma.
    humaid   : 9 sınıf; afet içi (4 afet birlikte) + birini dışarıda bırak (her afet için).

C (düzenlileştirme) değeri her deneyde val setinde küçük bir ızgaradan seçilir; test seti seçimde kullanılmaz.
Sonuçlar: reports/results_summary.csv, reports/results/*.json, reports/preds/*.npy
"""
import argparse
import time
import warnings

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.data import EVENTS, SEED, load_humaid, load_multilabel, subsample
from src.evaluate import (multiclass_report, multilabel_report, print_report, save_results,
                          tune_thresholds)

MODEL = "tfidf_lr"
C_GRID = [0.5, 2.0, 8.0]
# Küçük alt örneklemlerde bazı etiketlerin hiç pozitifi olmayabilir -> sklearn sabit tahminci kullanır ve uyarır
warnings.filterwarnings("ignore", message="Label .* is present in all training examples")
warnings.filterwarnings("ignore", message="Label not .* is present in all training examples")


# ----------------------------------------------------------------------------
# Öznitelikler
# ----------------------------------------------------------------------------
class Features:
    """İngilizce: sözcük 1-2 gram. Türkçe (eklemeli dil): sözcük 1-2 gram + karakter 2-5 gram."""

    def __init__(self, lang="en"):
        self.vecs = [TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)]
        if lang == "tr":
            self.vecs.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                             max_features=100000, sublinear_tf=True))

    @staticmethod
    def _finish(X):
        # İndeksleri önceden sırala: paralel işçiler salt-okunur kopya alır, kendileri sıralayamaz
        X = X.tocsr()
        X.sort_indices()
        return X

    def fit_transform(self, texts):
        return self._finish(hstack([v.fit_transform(texts) for v in self.vecs]))

    def transform(self, texts):
        return self._finish(hstack([v.transform(texts) for v in self.vecs]))


# ----------------------------------------------------------------------------
# Çok etiketli eğitim
# ----------------------------------------------------------------------------
def fit_multilabel(X, Y, C):
    clf = OneVsRestClassifier(LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=SEED),
                              n_jobs=-1)
    return clf.fit(X, Y)


def select_C_multilabel(Xtr, Ytr, Xva, Yva, labels):
    best = None
    for C in C_GRID:
        clf = fit_multilabel(Xtr, Ytr, C)
        pva = clf.predict_proba(Xva)
        thr = tune_thresholds(Yva, pva)
        score = multilabel_report(Yva, pva, labels, thr)["macro_f1"]
        print(f"    C={C:<5} val macro-F1 (ayarlı eşik) = {score:.4f}")
        if best is None or score > best[0]:
            best = (score, C, clf, pva, thr)
    return best[1], best[2], best[3], best[4]


def run_multilabel(d, dataset, lang, setting_prefix="", extra_tests=None, n_train=None):
    """d: load_multilabel çıktısı. extra_tests: {ad: (texts, Y, dataset_adı)} ek test setleri (ör. Türkçe)."""
    t0 = time.time()
    feats = Features(lang)
    Xtr = feats.fit_transform(d["train"]["text"])
    Xva, Xte = feats.transform(d["val"]["text"]), feats.transform(d["test"]["text"])
    labels = d["labels"]

    C, clf, pva, thr = select_C_multilabel(Xtr, d["train"]["y"], Xva, d["val"]["y"], labels)
    pte = clf.predict_proba(Xte)
    n = len(d["train"]["text"]) if n_train is None else n_train
    extra = {"C": C, "n_features": Xtr.shape[1]}

    for setting, t in [("thr0.5", 0.5), ("tuned_thr", thr)]:
        res = multilabel_report(d["test"]["y"], pte, labels, t)
        name = f"{setting_prefix}{setting}"
        save_results(res, MODEL, dataset, name, n_train=n, probs=pte, extra=extra,
                     notes=f"C={C}; eşik val'de ayarlandı" if setting == "tuned_thr" else f"C={C}")
        print_report(res, f"  {dataset} / {name}")

    for test_name, (texts, Y, ds_name) in (extra_tests or {}).items():
        p = clf.predict_proba(feats.transform(texts))
        for setting, t in [("thr0.5", 0.5), ("tuned_thr", thr)]:
            res = multilabel_report(Y, p, labels, t)
            name = f"{test_name}_{setting}"
            save_results(res, MODEL, ds_name, name, n_train=n, probs=p, extra=extra,
                         notes=f"C={C}; eğitim: {dataset}; eşik {dataset} val'inde ayarlandı")
            print_report(res, f"  {ds_name} / {name}")
    print(f"  süre: {time.time() - t0:.1f} sn")


# ----------------------------------------------------------------------------
# Deneyler
# ----------------------------------------------------------------------------
def exp_appen():
    print("=" * 70 + "\nAPPEN (34 etiket)\n" + "=" * 70)
    run_multilabel(load_multilabel("appen"), "appen", "en")


def exp_transfer():
    print("=" * 70 + "\nAKTARIM: Appen (8 ortak + ilgili) -> Türkçe zero-shot\n" + "=" * 70)
    en = load_multilabel("appen_common")
    tr = load_multilabel("turkish")  # varsayılan: 8 ortak + ilgili, aynı sıra
    assert tr["labels"] == en["labels"]
    run_multilabel(en, "appen_common", "en",
                   extra_tests={"zeroshot_from_appen": (tr["test"]["text"], tr["test"]["y"], "turkish")})


def exp_turkish():
    print("=" * 70 + "\nTÜRKÇE İÇİ (8 ortak + ilgili) öğrenme eğrisi\n" + "=" * 70)
    tr = load_multilabel("turkish")
    for n in [100, 500, None]:
        tag = "all" if n is None else str(n)
        print(f"-- train boyutu: {tag}")
        d = dict(tr, train=subsample(tr["train"], n))
        run_multilabel(d, "turkish", "tr", setting_prefix=f"tr_n{tag}_")


def exp_humaid():
    print("=" * 70 + "\nHUMAID (9 sınıf)\n" + "=" * 70)
    for test_event in [None] + EVENTS:
        setting = "in_domain" if test_event is None else f"loeo_{test_event}"
        t0 = time.time()
        h = load_humaid(test_event)
        feats = Features("en")
        Xtr = feats.fit_transform(h["train"]["text"])
        Xva, Xte = feats.transform(h["val"]["text"]), feats.transform(h["test"]["text"])

        best = None
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(Xtr, h["train"]["y"])
            score = multiclass_report(h["val"]["y"], clf.predict_proba(Xva), h["labels"])["macro_f1"]
            if best is None or score > best[0]:
                best = (score, C, clf)
        _, C, clf = best
        pte = clf.predict_proba(Xte)
        res = multiclass_report(h["test"]["y"], pte, h["labels"])

        # Afet içi ayarda her afetin ayrı skoru da kaydedilir (LOEO ile karşılaştırmak için)
        extra = {"C": C, "test_event": test_event}
        if test_event is None:
            ev = np.array(h["test"]["df"]["event"])
            extra["per_event_macro_f1"] = {
                e: multiclass_report(h["test"]["y"][ev == e], pte[ev == e], h["labels"])["macro_f1"] for e in EVENTS}
        save_results(res, MODEL, "humaid", setting, n_train=len(h["train"]["text"]), probs=pte, extra=extra,
                     notes=f"C={C}")
        print_report(res, f"  humaid / {setting}")
        if "per_event_macro_f1" in extra:
            print("    afet bazlı macro-F1:", {k: round(v, 4) for k, v in extra["per_event_macro_f1"].items()})
        print(f"    C={C}, süre: {time.time() - t0:.1f} sn")


EXPERIMENTS = {"appen": exp_appen, "transfer": exp_transfer, "turkish": exp_turkish, "humaid": exp_humaid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPERIMENTS) + ["all"], default="all")
    args = ap.parse_args()
    np.random.seed(SEED)
    for name, fn in EXPERIMENTS.items():
        if args.exp in ("all", name):
            fn()


if __name__ == "__main__":
    main()
