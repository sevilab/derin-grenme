"""
Adım 7 - Afet mesajı sınıflandırma uygulaması (Gradio).

Sekmeler:
  1. Mesaj analizi: 8 yardım kategorisi + "yardımla ilgili" olasılıkları (XLM-R), eşiklere göre karar, "emin değilim"
     uyarısı; kural tabanlı öncelik, konum, kişi sayısı ve önerilen ekip (app/rules.py); taban modelle
     (TF-IDF + LR) karşılaştırma.
  2. Mesaj akışı / pano: tek tek girilen ve CSV/TXT ile yüklenen mesajlar oturum boyunca birikir; önceliğe göre kuyruk,
     insan incelemesi sayısı, ihtiyaç ve il dağılımı, CSV olarak indirme.
  3. Proje sonuçları: model karşılaştırma tabloları ve grafikler (reports/ klasöründe ne varsa).

"Emin değilim": bir olasılık karar eşiğine log-odds ölçeğinde δ'dan yakınsa mesaj insan incelemesine yönlendirilir
(neden log-odds: src/uncertainty.py). Mesajlar modele eğitimdeki temizlikten geçirilerek verilir (prepare_data.clean_tr:
telefon -> [TEL], bağlantı -> [URL]); model eğitimde telefon numarası hiç görmedi.

Model: XLM-R (önce İngilizce Appen, sonra Türkçe ile ince ayar; models/xlmr_from_appen_turkish).
Eşikler ve varsayılan δ modelin labels_thresholds.json dosyasından okunur.
Karşılaştırma modeli: models/tfidf_turkish/model.joblib (yoksa: python -m src.save_tfidf_app).

Çalıştırma (proje kökünden):
    python -m app.app --model-dir models/xlmr_from_appen_turkish            # yerelde: http://127.0.0.1:7860
    python -m app.app --model-dir models/xlmr_from_appen_turkish --share    # Colab: paylaşılabilir bağlantı
"""
import argparse
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app import rules
from prepare_data import clean_tr

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SAMPLE_CSV = Path(__file__).resolve().parent / "ornek_mesajlar.csv"
DEFAULT_TFIDF = ROOT / "models" / "tfidf_turkish" / "model.joblib"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128
DEFAULT_MARGIN = 1.0      # log-odds; src/uncertainty.py çalıştırılmadıysa
BATCH_SIZE = 32
MAX_MESSAGES = 2000       # toplu analizde en fazla mesaj (CPU'da ~1 sn / 10 mesaj)
TEXT_COLUMNS = ["text", "mesaj", "message", "metin"]

NAMES = {"arama_kurtarma": "Arama-kurtarma / enkaz", "barinma": "Barınma / ısınma", "gida": "Gıda", "su": "Su",
         "giysi": "Giysi", "saglik": "Sağlık", "elektrik": "Elektrik", "ulasim": "Ulaşım / lojistik",
         "ilgili": "Yardımla ilgili"}
RELEVANT = "ilgili"
NEEDS = [l for l in NAMES if l != RELEVANT]
MODEL_NAMES = {"tfidf_lr": "TF-IDF + LR", "textcnn": "TextCNN", "textcnn_glove": "TextCNN + GloVe",
               "bilstm": "BiLSTM", "cnn_bilstm": "CNN-BiLSTM", "distilbert": "DistilBERT", "xlmr": "XLM-R",
               "xlmr_from_appen": "XLM-R (EN → TR)"}
QUEUE_COLS = ["Öncelik", "Karar", "Mesaj", "İhtiyaçlar", "Kontrol edilmeli", "Konum", "Kişi", "Zaman"]

# Uydurma örnekler (gerçek mesaj değil; kişisel bilgi yok)
EXAMPLES = [
    "Hatay Antakya Lale Sokak no 5, enkaz altında 3 kişi var, ses geliyor",
    "Kahramanmaraş Elbistan'da çadır kentte 2 bebek ve yaşlılar var, battaniye ve su lazım",
    "Yaralılar var, ilaç ve doktor gerekiyor",
    "Jeneratör lazım, iki gündür elektrik yok",
    "Yardım malzemelerini taşımak için kamyon gerekiyor",
    "Herkese geçmiş olsun, çok üzgünüz",
    "Mahallede içme suyu ve bebek maması bitti",
    "We urgently need water and food at the camp",
]


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _cell(s):
    """Markdown tablosu hücresi: satır sonu ve | karakteri tabloyu bozmasın."""
    return str(s).replace("|", "/").replace("\n", " ")


# ----------------------------------------------------------------------------
# Modeller
# ----------------------------------------------------------------------------
class Classifier:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        meta_path = model_dir / "labels_thresholds.json"
        if not meta_path.exists():
            raise SystemExit(f"{meta_path} bulunamadı. Modeli Drive'daki afet_projesi/models/ klasöründen indirip "
                             f"{model_dir} altına koyun.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.labels = meta["labels"]
        if RELEVANT not in self.labels or any(l not in NAMES for l in self.labels):
            raise SystemExit("Bu uygulama 8 ortak yardım sınıfı + 'ilgili' etiketli Türkçe model bekler "
                             f"(ör. models/xlmr_from_appen_turkish). Bu modelin etiketleri: {self.labels}")
        self.thr = np.asarray(meta["thresholds"], dtype=float)
        self.margin = float(meta.get("uncertain_logit_margin", DEFAULT_MARGIN))   # eski "uncertain_margin" (olasılık) okunmaz
        self.margin_from_data = "uncertain_logit_margin" in meta
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE).eval()

    @torch.no_grad()
    def proba_batch(self, texts):
        """Temizlenmiş metinler -> olasılıklar (n x etiket). Benzer uzunluklar aynı batch'e girer."""
        out = np.zeros((len(texts), len(self.labels)))
        order = np.argsort([len(t) for t in texts])
        for i in range(0, len(texts), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            enc = self.tokenizer([texts[k] for k in idx], truncation=True, max_length=MAX_LEN, padding=True,
                                 return_tensors="pt").to(DEVICE)
            out[idx] = torch.sigmoid(self.model(**enc).logits.float()).cpu().numpy()
        return out

    def proba(self, text):
        return self.proba_batch([text])[0]

    def analyze(self, raw, margin, p=None):
        """Bir mesajın tüm analizi: model kararları + kural tabanlı bilgiler."""
        raw = (raw or "").strip()
        clean = clean_tr(raw)
        p = np.asarray(self.proba(clean) if p is None else p, dtype=float)
        uncertain = np.abs(logit(p) - logit(self.thr)) < margin
        positive = p >= self.thr
        info = rules.analyze_text(raw)
        level, reasons = rules.priority(self.labels, positive, uncertain, info, RELEVANT)
        return {"text": raw, "clean": clean, "p": p, "positive": positive, "uncertain": uncertain, "info": info,
                "level": level, "reasons": reasons, "routes": rules.routes(self.labels, positive, uncertain),
                "truncated": len(self.tokenizer(clean)["input_ids"]) > MAX_LEN}

    def analyze_many(self, texts, margin):
        probs = self.proba_batch([clean_tr(t) for t in texts])
        return [self.analyze(t, margin, p) for t, p in zip(texts, probs)]


class TfidfModel:
    """Karşılaştırma için taban model (src/save_tfidf_app.py ile kaydedilir)."""

    def __init__(self, path):
        import joblib
        m = joblib.load(path)
        self.features, self.clf, self.labels = m["features"], m["clf"], m["labels"]
        self.thr = np.asarray(m["thresholds"], dtype=float)

    def proba(self, clean_text):
        return self.clf.predict_proba(self.features.transform([clean_text]))[0]


# ----------------------------------------------------------------------------
# Tek mesaj: çıktı metinleri
# ----------------------------------------------------------------------------
def decision_md(clf, res):
    lab, p, pos, unc = clf.labels, res["p"], res["positive"], res["uncertain"]
    needs = [j for j, l in enumerate(lab) if l != RELEVANT and pos[j]]
    sure = [NAMES[lab[j]] for j in needs if not unc[j]]
    check = [f"{NAMES[l]} ({p[j]:.2f}, eşik {clf.thr[j]:.2f})" for j, l in enumerate(lab) if unc[j]]

    lines = [f"## Öncelik: {rules.BADGE[res['level']]}", f"*Kural tabanlı öneri: {'; '.join(res['reasons'])}*"]
    lines.append("### ⚠️ Emin değilim: insan incelemesine yönlendirin" if unc.any() else "### ✅ Otomatik karar")
    if sure:
        lines.append("**Tespit edilen ihtiyaçlar:** " + ", ".join(sure))
    if check:
        lines.append("**Kontrol edilmeli (eşiğe çok yakın):** " + ", ".join(check))
    if not needs:
        lines.append("**Yardımla ilgili, ama belirli bir kategori bulunamadı.**" if pos[lab.index(RELEVANT)]
                     else "**Yardım talebi gibi görünmüyor.**")
    if res["routes"]:
        lines.append("**Önerilen yönlendirme:** " + ", ".join(res["routes"]))
    if res["truncated"]:
        lines.append(f"*Not: mesaj {MAX_LEN} tokendan uzun; model yalnızca baş kısmını okudu.*")
    return "\n\n".join(lines)


def info_md(res):
    i = res["info"]
    rows = [("Konum (il / ilçe)", rules.place_text(i["places"])), ("Adres ipucu", ", ".join(i["address"])),
            ("Kişi sayısı", ", ".join(i["people"])), ("Hayati sinyal", ", ".join(i["life"])),
            ("Hassas grup", ", ".join(i["vulnerable"])), ("Acil ifadesi", ", ".join(i["urgent"])),
            ("Telefon numarası", "var (modele [TEL] olarak verildi)" if i["phone"] else "yok"),
            ("Dil", i["language"])]
    md = ["#### Mesajdan çıkarılan bilgiler", "*Kural tabanlı (model değil); doğruluğu ölçülmedi.*", "",
          "| Bilgi | Değer |", "|---|---|"]
    md += [f"| {k} | {_cell(v) or '—'} |" for k, v in rows]
    if res["clean"] != res["text"]:
        md += ["", f"**Modelin gördüğü metin** (eğitimdeki gibi maskelenmiş): {res['clean']}"]
    return "\n".join(md)


def label_table(clf, res):
    return [[NAMES[l], round(float(res["p"][j]), 3), round(float(clf.thr[j]), 2),
             "Belirsiz" if res["uncertain"][j] else ("Var" if res["positive"][j] else "Yok")]
            for j, l in enumerate(clf.labels)]


def tfidf_md(clf, tfidf, res):
    if tfidf is None:
        return "*TF-IDF modeli bulunamadı. Oluşturmak için proje kökünde: `python -m src.save_tfidf_app`*"
    pt = tfidf.proba(res["clean"])
    lines = ["Aynı Türkçe eğitim verisiyle (5.595 mesaj) eğitilmiş sözcük tabanlı taban model. Türkçe test makro-F1: "
             "TF-IDF + LR 0,829, XLM-R (EN → TR) 0,853.", "",
             "| Kategori | XLM-R (EN → TR) | TF-IDF + LR |", "|---|---|---|"]
    differ = []
    for j, l in enumerate(clf.labels):
        k = tfidf.labels.index(l)
        x_dec, t_dec = bool(res["positive"][j]), bool(pt[k] >= tfidf.thr[k])
        x_txt = ("Var" if x_dec else "Yok") + (" ⚠️" if res["uncertain"][j] else "")
        lines.append(f"| {NAMES[l]} | {res['p'][j]:.2f} → {x_txt} | {pt[k]:.2f} → {'Var' if t_dec else 'Yok'} |")
        if x_dec != t_dec:
            differ.append(NAMES[l])
    lines += ["", "**İki model aynı kararı verdi.**" if not differ
              else "**Farklı karar verilen kategoriler:** " + ", ".join(differ)]
    if res["uncertain"].any():
        lines += ["", "*⚠️: XLM-R'da eşiğe çok yakın (emin değil).*"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Mesaj akışı / pano
# ----------------------------------------------------------------------------
def log_row(clf, res, source):
    lab, pos, unc = clf.labels, res["positive"], res["uncertain"]
    row = {"Zaman": datetime.now().strftime("%H:%M:%S"), "Kaynak": source, "Öncelik": res["level"],
           "Karar": "İnsan incelemesi" if unc.any() else "Otomatik", "Mesaj": res["text"],
           "İhtiyaçlar": ", ".join(NAMES[l] for j, l in enumerate(lab) if l != RELEVANT and pos[j] and not unc[j]) or "—",
           "Kontrol edilmeli": ", ".join(NAMES[l] for j, l in enumerate(lab) if unc[j]) or "—",
           "Konum": rules.place_text(res["info"]["places"]) or "—",
           "Kişi": ", ".join(res["info"]["people"]) or "—",
           "Yönlendirme": ", ".join(res["routes"]) or "—",
           "_iller": sorted({il for il, _ in res["info"]["places"]}),
           "_ihtiyaclar": [l for j, l in enumerate(lab) if l != RELEVANT and pos[j]]}
    row.update({f"p_{l}": round(float(res["p"][j]), 4) for j, l in enumerate(lab)})
    return row


def empty_categories():
    return pd.DataFrame({"Kategori": [NAMES[l] for l in NEEDS], "Mesaj sayısı": [0] * len(NEEDS)})


def dashboard(log):
    """Özet, öncelik kuyruğu, ihtiyaç dağılımı ve il tablosu."""
    if not log:
        return ("*Henüz mesaj yok. \"Mesaj analizi\" sekmesinde sınıflandırılan ya da burada toplu yüklenen mesajlar "
                "bu panoda birikir.*", pd.DataFrame(columns=QUEUE_COLS), empty_categories(),
                pd.DataFrame(columns=["İl", "Mesaj sayısı"]))
    df = pd.DataFrame(log).iloc[::-1]                                   # en yeni üstte
    df["_sira"] = df["Öncelik"].map(rules.LEVELS.index)
    queue = df.sort_values("_sira", kind="stable")[QUEUE_COLS].copy()
    queue["Öncelik"] = queue["Öncelik"].map(rules.BADGE)
    queue["Mesaj"] = queue["Mesaj"].str.slice(0, 140)

    n = len(df)
    level_counts = df["Öncelik"].value_counts()
    n_human = int((df["Karar"] == "İnsan incelemesi").sum())
    need_counts = pd.Series([l for ls in df["_ihtiyaclar"] for l in ls]).value_counts()
    cats = empty_categories()
    cats["Mesaj sayısı"] = [int(need_counts.get(l, 0)) for l in NEEDS]
    provinces = pd.Series([il for ls in df["_iller"] for il in ls]).value_counts()
    il_table = pd.DataFrame({"İl": provinces.index, "Mesaj sayısı": provinces.values})

    summary = [f"**Toplam {n} mesaj** · " + " · ".join(f"{rules.BADGE[lv]}: {int(level_counts.get(lv, 0))}"
                                                     for lv in rules.LEVELS),
               f"**İnsan incelemesine giden:** {n_human} (%{100 * n_human / n:.0f}) · "
               f"**Konumu bulunamayan:** {int(sum(not ls for ls in df['_iller']))}"]
    if len(need_counts):
        summary.append("**En sık ihtiyaçlar:** " + ", ".join(f"{NAMES[l]} ({c})" for l, c in need_counts.head(3).items()))
    return "\n\n".join(summary), queue, cats, il_table


def read_messages(file, pasted):
    """CSV (text / mesaj / message / metin sütunu, yoksa ilk sütun; ilk satır başlık) veya TXT (her satır bir mesaj)."""
    texts = []
    if file:
        path = Path(file if isinstance(file, str) else file.name)
        if path.suffix.lower() == ".txt":
            raw = path.read_bytes()
            try:
                lines = raw.decode("utf-8-sig").splitlines()
            except UnicodeDecodeError:
                lines = raw.decode("cp1254").splitlines()
        else:
            try:
                df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
            except UnicodeDecodeError:
                df = pd.read_csv(path, encoding="cp1254", dtype=str)
            col = next((c for c in df.columns if str(c).strip().lower() in TEXT_COLUMNS), df.columns[0])
            lines = df[col].dropna().tolist()
        texts += lines
    if pasted:
        texts += pasted.splitlines()
    texts = [t.strip() for t in texts if t and t.strip()]
    note = ""
    if len(texts) > MAX_MESSAGES:
        note = f" İlk {MAX_MESSAGES} mesaj alındı ({len(texts)} mesaj vardı)."
        texts = texts[:MAX_MESSAGES]
    return texts, note


def export_log(log):
    if not log:
        return None
    df = pd.DataFrame(log)
    df["İller"] = df.pop("_iller").map(", ".join)
    df["İhtiyaç kodları"] = df.pop("_ihtiyaclar").map(", ".join)
    f = tempfile.NamedTemporaryFile(prefix="afet_mesajlari_", suffix=".csv", delete=False)
    f.close()
    df.to_csv(f.name, index=False, encoding="utf-8-sig")
    return f.name


# ----------------------------------------------------------------------------
# Proje sonuçları
# ----------------------------------------------------------------------------
REPORTED = """
#### Ana bulgular (Colab, T4 GPU, tek tohum)
**Katkımız: İngilizce afet verisiyle eğitilen XLM-R, Türkçe mesajlarda.** Türkçe test makro-F1 (ayarlı eşik):

| Eğitimdeki Türkçe örnek | TF-IDF + LR | XLM-R (yalnızca TR) | XLM-R (EN → TR) |
|---|---|---|---|
| 0 (zero-shot) | 0,100 | — | **0,312** |
| 100 | 0,462 | 0,266 | **0,588** |
| 500 | 0,613 | 0,517 | **0,694** |
| tümü (5.595) | 0,829 | **0,880** | 0,853 |

İngilizce ön eğitim Türkçe veri azken çok kazandırıyor: EN → TR, 100 Türkçe örnekle yalnızca-TR modelin 500 örnekle
aldığı skoru geçiyor. Afetin ilk günlerinde etiketli veri az olacağı için pratik anlamı bu. Türkçe verinin tamamıyla bu
üstünlük görülmüyor (önceki bir koşuda EN → TR 0,909 almıştı; tek tohumla farkın yönü kesin değil).

**Appen, 34 etiket (İngilizce), test mikro / makro-F1 (ayarlı eşik):** TF-IDF + LR 0,731 / 0,548 · TextCNN + GloVe
0,715 / 0,525 · BiLSTM 0,715 / 0,495 · CNN-BiLSTM 0,696 / 0,472 · DistilBERT **0,756 / 0,551**

**"Emin değilim" eşiği (Türkçe test, δ = 1,0):** mesajların %89,2'sine otomatik karar verilir; bu kararların %94,5'inde
9 etiketin hepsi doğru (tüm mesajlarda %88,8). İnsana giden %10,8'lik kısım hataların yaklaşık %56'sını içeriyor.
"""

TR_SETTINGS = [("zeroshot_from_appen_tuned_thr", "0 (zero-shot)"), ("tr_n100_tuned_thr", "100"),
               ("tr_n500_tuned_thr", "500"), ("tr_nall_tuned_thr", "tümü (5.595)")]


def results_section():
    gr.Markdown(REPORTED)
    path = REPORTS / "results_summary.csv"
    if not path.exists():
        gr.Markdown("*Bu bilgisayarda `reports/results_summary.csv` yok.*")
    else:
        df = pd.read_csv(path)
        models = sorted(set(df.model), key=lambda m: list(MODEL_NAMES).index(m) if m in MODEL_NAMES else 99)
        gr.Markdown(f"#### Bu bilgisayardaki sonuç dosyası (`reports/results_summary.csv`)\n"
                    f"Bulunan modeller: {', '.join(MODEL_NAMES.get(m, m) for m in models)}."
                    + ("" if len(models) > 1 else " Diğer modellerin sonuçları için Drive'daki `afet_projesi/reports/` "
                       "klasörünü projedeki `reports/` klasörüne kopyalayın."))
        tr = df[(df.dataset == "turkish") & df.setting.isin([s for s, _ in TR_SETTINGS])]
        if len(tr):
            t = tr.pivot_table(index="setting", columns="model", values="macro_f1")
            t = t.reindex([s for s, _ in TR_SETTINGS]).rename(index=dict(TR_SETTINGS))
            t = t.rename(columns=lambda m: MODEL_NAMES.get(m, m)).round(3).reset_index()
            gr.Dataframe(t.rename(columns={"setting": "Türkçe örnek"}), label="Türkçe test, makro-F1 (ayarlı eşik)",
                         interactive=False)
        ap = df[(df.dataset == "appen") & (df.setting == "tuned_thr")][["model", "micro_f1", "macro_f1"]]
        if len(ap):
            ap = ap.assign(model=ap.model.map(lambda m: MODEL_NAMES.get(m, m))).round(3)
            gr.Dataframe(ap.rename(columns={"model": "Model", "micro_f1": "mikro-F1", "macro_f1": "makro-F1"}),
                         label="Appen 34 etiket, test (ayarlı eşik)", interactive=False)
        hu = df[df.dataset == "humaid"]
        if len(hu):
            h = hu.pivot_table(index="setting", columns="model", values="macro_f1")
            h = h.rename(columns=lambda m: MODEL_NAMES.get(m, m)).round(3).reset_index()
            gr.Dataframe(h.rename(columns={"setting": "Ayar"}), label="HumAID, test makro-F1", interactive=False)

    figures = [("learning_curve_tr.png", "Öğrenme eğrisi: İngilizce → Türkçe aktarım"),
               ("uncertainty_tr.png", "\"Emin değilim\" payı: kapsama ve doğruluk dengesi")]
    with gr.Row():
        for name, title in figures:
            fig = REPORTS / "figures" / name
            if fig.exists():
                gr.Image(str(fig), label=title, interactive=False)
            else:
                gr.Markdown(f"*{title}: `reports/figures/{name}` bu bilgisayarda yok (Drive'daki reports/ klasöründe).*")


# ----------------------------------------------------------------------------
# Arayüz
# ----------------------------------------------------------------------------
def build(clf, tfidf=None):
    def run_single(text, margin, log, add_to_log=True):
        text = (text or "").strip()
        if not text:
            return ({}, "Bir mesaj yazın.", "", [], "", log, *dashboard(log))
        res = clf.analyze(text, margin)
        if add_to_log:
            log = log + [log_row(clf, res, "tek mesaj")]
        probs = {NAMES[l]: float(res["p"][j]) for j, l in enumerate(clf.labels)}
        return (probs, decision_md(clf, res), info_md(res), label_table(clf, res), tfidf_md(clf, tfidf, res), log,
                *dashboard(log))

    def run_batch(file, pasted, margin, log):
        texts, note = read_messages(file, pasted)
        if not texts:
            return ("*Mesaj bulunamadı: bir CSV/TXT dosyası yükleyin ya da mesajları yapıştırın.*", log, *dashboard(log))
        t0 = time.time()
        log = log + [log_row(clf, r, "toplu") for r in clf.analyze_many(texts, margin)]
        return (f"**{len(texts)} mesaj analiz edildi** ({time.time() - t0:.1f} sn).{note}", log, *dashboard(log))

    with gr.Blocks(title="Afet mesajı sınıflandırma") as demo:
        log = gr.State([])
        gr.Markdown(
            "# Afet mesajı → yardım kategorisi\n"
            "Model: XLM-R, önce İngilizce afet mesajlarıyla (Appen), sonra 2023 Kahramanmaraş depremi Türkçe "
            "mesajlarıyla ince ayarlandı. Bir mesajda birden fazla ihtiyaç olabilir. Öncelik, konum ve kişi sayısı "
            "kural tabanlıdır (model değil).\n\n"
            "*Ders projesi demosudur; gerçek bir afette tek başına karar aracı olarak kullanılmamalıdır.*")

        with gr.Tabs():
            with gr.Tab("Mesaj analizi"):
                with gr.Row():
                    with gr.Column():
                        text = gr.Textbox(label="Mesaj", lines=4,
                                          placeholder="Örn. Enkaz altında kalanlar var, ekip lazım")
                        margin = gr.Slider(
                            0.0, 4.0, value=clf.margin, step=0.25, label="'Emin değilim' payı δ (log-odds)",
                            info=("Bir olasılık karar eşiğine log-odds ölçeğinde δ'dan yakınsa mesaj insana "
                                  "yönlendirilir; δ büyüdükçe daha çok mesaj insana gider. "
                                  + ("Varsayılan değer Türkçe val setinde seçildi." if clf.margin_from_data
                                     else "Varsayılan değer elle verildi (src/uncertainty.py çalıştırılmadı).")))
                        button = gr.Button("Sınıflandır", variant="primary")
                        gr.Examples(EXAMPLES, inputs=text)
                        gr.Markdown(
                            "*Not: \"Mahallede içme suyu ve bebek maması bitti\" bilerek konmuş zor bir örnektir. "
                            "Eğitim verisinde kısa mesajların çoğu yardımla ilgisiz olduğu için model bu mesajı yanlış "
                            "sınıflandırabilir. Model burada yanlış ama emin olduğu için \"emin değilim\" uyarısı da "
                            "çıkmayabilir: uyarı yalnızca eşiğe yakın olasılıkları yakalar.*")
                    with gr.Column():
                        decision = gr.Markdown()
                        info = gr.Markdown()
                with gr.Row():
                    probs = gr.Label(label="Olasılıklar (XLM-R)", num_top_classes=len(clf.labels))
                    table = gr.Dataframe(headers=["Kategori", "Olasılık", "Eşik", "Karar"],
                                         label="Etiket bazında karar", interactive=False)
                with gr.Accordion("Taban modelle karşılaştır: TF-IDF + LR", open=False):
                    tfidf_out = gr.Markdown()

            with gr.Tab("Mesaj akışı / pano"):
                gr.Markdown("Gelen mesajları toplu analiz edin: öncelik sırasına dizilir, emin olunmayanlar insan "
                            "incelemesine ayrılır. \"Mesaj analizi\" sekmesinde sınıflandırılan mesajlar da buraya "
                            "eklenir. Liste yalnızca bu tarayıcı oturumunda tutulur, hiçbir yere kaydedilmez.")
                with gr.Row():
                    file_in = gr.File(label="CSV (text sütunu) veya TXT (her satır bir mesaj)",
                                      file_types=[".csv", ".txt"])
                    pasted = gr.Textbox(label="ya da mesajları yapıştırın (her satır bir mesaj)", lines=6)
                with gr.Row():
                    batch_btn = gr.Button("Toplu analiz et", variant="primary")
                    sample_btn = gr.Button("Örnek mesajları analiz et")
                    clear_btn = gr.Button("Akışı temizle")
                status = gr.Markdown()
                summary = gr.Markdown()
                queue = gr.Dataframe(label="Öncelik kuyruğu (en acil üstte)", interactive=False, wrap=True)
                with gr.Row():
                    cat_plot = gr.BarPlot(empty_categories(), x="Kategori", y="Mesaj sayısı",
                                          title="İhtiyaç dağılımı (model kararı)")
                    il_table = gr.Dataframe(label="İllere göre mesaj sayısı (kural tabanlı)", interactive=False)
                with gr.Row():
                    export_btn = gr.Button("Akışı CSV olarak indir")
                    export_file = gr.File(label="İndirilecek dosya", interactive=False)

            with gr.Tab("Proje sonuçları"):
                results_section()

        dash = [summary, queue, cat_plot, il_table]
        single_out = [probs, decision, info, table, tfidf_out, log] + dash
        button.click(run_single, inputs=[text, margin, log], outputs=single_out)
        text.submit(run_single, inputs=[text, margin, log], outputs=single_out)
        margin.change(lambda t, m, lg: run_single(t, m, lg, add_to_log=False), inputs=[text, margin, log],
                      outputs=single_out)
        batch_btn.click(run_batch, inputs=[file_in, pasted, margin, log], outputs=[status, log] + dash)
        sample_btn.click(lambda m, lg: run_batch(str(SAMPLE_CSV), "", m, lg), inputs=[margin, log],
                         outputs=[status, log] + dash)
        clear_btn.click(lambda: ("", [], *dashboard([])), inputs=None, outputs=[status, log] + dash)
        export_btn.click(export_log, inputs=[log], outputs=export_file)
        demo.load(lambda: dashboard([]), inputs=None, outputs=dash)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/xlmr_from_appen_turkish")
    ap.add_argument("--tfidf", default=str(DEFAULT_TFIDF), help="karşılaştırma modeli (src/save_tfidf_app.py)")
    ap.add_argument("--share", action="store_true", help="paylaşılabilir genel bağlantı (Colab'da gerekli)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    clf = Classifier(args.model_dir)
    tfidf = TfidfModel(args.tfidf) if Path(args.tfidf).exists() else None
    print(f"Model yüklendi: {args.model_dir} | cihaz: {DEVICE} | δ = {clf.margin} | "
          f"TF-IDF karşılaştırma: {'var' if tfidf else 'yok (python -m src.save_tfidf_app)'}")
    build(clf, tfidf).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
