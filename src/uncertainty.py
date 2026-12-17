"""
Adım 7 - "Emin değilim" eşiği: model ne zaman karar vermeli, ne zaman mesajı insana bırakmalı?

Kural: her etiketin karar eşiği t (val'de ayarlanmış) var. Bir mesajda herhangi bir etiketin olasılığı eşiğe
log-odds ölçeğinde δ'dan yakınsa (|logit(p) - logit(t)| < δ) model o mesajda "emin değil" sayılır ve mesaj insan
incelemesine yönlendirilir. δ büyüdükçe daha az mesaj otomatik karara kalır (kapsama düşer), ama kalanlar daha doğru olur.

Neden log-odds: ilk sürüm olasılık farkı kullanıyordu (|p - t| < δ). Eşik düşükken (ör. t = 0.10) bu, p = 0.001 gibi
çok emin bir "yok" kararını da "belirsiz" sayıyordu; δ = t olunca kapsama birden sıfıra düşüyordu. Log-odds ölçeğinde
0.001 ile 0.10 birbirinden uzak (|-6.9 - (-2.2)| = 4.7), 0.08 ile 0.10 yakın (0.24): eşiğe yakınlık her eşikte adil ölçülür.
δ = 1 kabaca "olasılığın odds'u eşiğinkinin 2,7 katından az farklı" demektir.

δ seçimi Türkçe VAL setinde yapılır: otomatik karar verilen mesajlarda tam doğruluk (9 etiketin hepsi doğru)
hedefi (--target, varsayılan 0.90) tutturan en küçük δ. Test sonuçları yalnızca raporlanır.
Seçilen δ modelin labels_thresholds.json dosyasına "uncertain_logit_margin" olarak yazılır; uygulama varsayılan olarak bunu kullanır.

Çalıştırma (proje kökünden):
    python -m src.uncertainty --model-dir models/xlmr_from_appen_turkish
Çıktılar: reports/uncertainty_tr.csv, reports/figures/uncertainty_tr.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import load_multilabel
from src.evaluate import REPORTS
from src.train_utils import DEVICE
from src.transformer import predict_logits, tokenize

GRID = np.round(np.arange(0.0, 4.01, 0.25), 2)       # log-odds biriminde
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def margin_stats(y, p, thr, delta):
    """Bir δ için: kapsama, otomatik kararların doğruluğu ve insana giden mesajların doğruluğu."""
    pred = (p >= thr).astype(int)
    sure = (np.abs(logit(p) - logit(thr)) >= delta).all(axis=1)
    exact = (pred == y).all(axis=1)
    row = {"delta": float(delta), "coverage": float(sure.mean()), "n_auto": int(sure.sum()),
           "auto_exact_acc": float(exact[sure].mean()) if sure.any() else float("nan"),
           "auto_micro_f1": float(f1_score(y[sure], pred[sure], average="micro", zero_division=0)) if sure.any()
           else float("nan"),
           "human_exact_acc": float(exact[~sure].mean()) if (~sure).any() else float("nan")}
    return row


def choose_delta(val_rows, target, min_coverage=0.5):
    """Val'de otomatik kararların tam doğruluğu hedefi tutan en küçük δ (en yüksek kapsama).
    Hedef hiç tutmazsa: mesajların en az yarısına karar verilen δ'lar içinde doğruluğu en yüksek olan (yoksa 0)."""
    ok = [r for r in val_rows if r["n_auto"] > 0 and r["auto_exact_acc"] >= target]
    if ok:
        return min(ok, key=lambda r: r["delta"])["delta"]
    print(f"UYARI: val'de hiçbir δ ile otomatik kararların doğruluğu {target} hedefine ulaşmadı.")
    wide = [r for r in val_rows if r["coverage"] >= min_coverage and r["n_auto"] > 0]
    return max(wide, key=lambda r: r["auto_exact_acc"])["delta"] if wide else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/xlmr_from_appen_turkish")
    ap.add_argument("--target", type=float, default=0.90, help="otomatik kararlarda hedef tam doğruluk (val)")
    ap.add_argument("--reports-dir", default=str(REPORTS))
    ap.add_argument("--quick", action="store_true", help="az veri; sadece kod testi")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    meta_path = model_dir / "labels_thresholds.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    thr = np.asarray(meta["thresholds"])
    d = load_multilabel("turkish")
    assert d["labels"] == meta["labels"], "Modelin etiketleri Türkçe setin ortak etiketleriyle aynı değil"

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    probs, ys = {}, {}
    for split in ["val", "test"]:
        texts, y = d[split]["text"], d[split]["y"]
        if args.quick:
            texts, y = texts[:150], y[:150]
        probs[split] = torch.sigmoid(predict_logits(model, tokenize(tokenizer, texts), tokenizer.pad_token_id)).numpy()
        ys[split] = y

    rows = [{"split": s, **margin_stats(ys[s], probs[s], thr, delta)} for s in ["val", "test"] for delta in GRID]
    df = pd.DataFrame(rows)
    delta = choose_delta([r for r in rows if r["split"] == "val"], args.target)

    reports = Path(args.reports_dir)
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    df.to_csv(reports / "uncertainty_tr.csv", index=False, float_format="%.4f")
    meta.pop("uncertain_margin", None)          # ilk sürümün olasılık birimindeki değeri: artık kullanılmıyor
    meta.update({"uncertain_logit_margin": delta, "uncertain_target": args.target})
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 140)
    print("Türkçe set, 'emin değilim' payı δ (otomatik karar = tüm etiketlerde |logit(p) - logit(eşik)| >= δ):")
    print(df.pivot(index="delta", columns="split", values=["coverage", "auto_exact_acc", "human_exact_acc"])
          .round(3).to_string())
    base = df[(df.split == "test") & (df.delta == 0.0)].iloc[0]
    chosen = df[(df.split == "test") & (df.delta == delta)].iloc[0]
    val_acc = df[(df.split == "val") & (df.delta == delta)].iloc[0].auto_exact_acc
    status = "hedef tuttu" if val_acc >= args.target else "HEDEF TUTMADI, yedek kural"
    print(f"\nSeçilen δ = {delta} (val'de otomatik kararların tam doğruluğu {val_acc:.3f}, hedef {args.target}: {status})")
    print(f"TEST: δ=0 (her mesaja karar)  -> tam doğruluk {base.auto_exact_acc:.3f}")
    print(f"TEST: δ={delta:<5}               -> mesajların %{100 * chosen.coverage:.1f}'i otomatik, "
          f"tam doğruluk {chosen.auto_exact_acc:.3f}; insana giden %{100 * (1 - chosen.coverage):.1f}'in "
          f"tam doğruluğu {chosen.human_exact_acc:.3f}")
    print(f"δ {meta_path} dosyasına yazıldı.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for split, style in [("val", "--"), ("test", "-")]:
        part = df[df.split == split]
        ax.plot(part.delta, part.coverage, style, color="tab:blue", label=f"kapsama ({split})")
        ax.plot(part.delta, part.auto_exact_acc, style, color="tab:green", label=f"otomatik kararların doğruluğu ({split})")
    ax.axvline(delta, color="gray", lw=1)
    ax.text(delta, 0.02, f" seçilen δ={delta}", color="gray")
    ax.set_xlabel("'Emin değilim' payı δ (log-odds)")
    ax.set_ylabel("oran")
    ax.set_ylim(0, 1.02)
    ax.set_title("Türkçe: kapsama ve doğruluk dengesi (XLM-R EN → TR)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(reports / "figures" / "uncertainty_tr.png", dpi=150)
    print(f"Grafik: {reports / 'figures' / 'uncertainty_tr.png'}")


if __name__ == "__main__":
    main()
