"""
Adım 7 - Afet mesajı sınıflandırma uygulaması (Gradio).

Mesaj yazılır -> 8 yardım kategorisi + "yardımla ilgili" için olasılıklar, eşiklere göre karar ve
"emin değilim" uyarısı (bir olasılık karar eşiğine log-odds ölçeğinde δ'dan yakınsa mesaj insan incelemesine
yönlendirilir; neden log-odds: src/uncertainty.py).

Model: XLM-R (önce İngilizce Appen, sonra Türkçe ile ince ayar; models/xlmr_from_appen_turkish).
Eşikler ve varsayılan δ modelin labels_thresholds.json dosyasından okunur (δ: src/uncertainty.py).

Çalıştırma (proje kökünden):
    python -m app.app --model-dir models/xlmr_from_appen_turkish            # yerelde: http://127.0.0.1:7860
    python -m app.app --model-dir models/xlmr_from_appen_turkish --share    # Colab: paylaşılabilir bağlantı
"""
import argparse
import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128
DEFAULT_MARGIN = 1.0      # log-odds; src/uncertainty.py çalıştırılmadıysa

NAMES = {"arama_kurtarma": "Arama-kurtarma / enkaz", "barinma": "Barınma / ısınma", "gida": "Gıda", "su": "Su",
         "giysi": "Giysi", "saglik": "Sağlık", "elektrik": "Elektrik", "ulasim": "Ulaşım / lojistik",
         "ilgili": "Yardımla ilgili"}
RELEVANT = "ilgili"

# Uydurma örnekler (gerçek mesaj değil; kişisel bilgi yok)
EXAMPLES = [
    "Enkaz altında ses geliyor, acil kurtarma ekibi lazım",
    "Çadır ve battaniye ihtiyacımız var, geceleri çok soğuk",
    "Mahallede içme suyu ve bebek maması bitti",
    "Yaralılar var, ilaç ve doktor gerekiyor",
    "Jeneratör lazım, iki gündür elektrik yok",
    "Yardım malzemelerini taşımak için kamyon gerekiyor",
    "Herkese geçmiş olsun, çok üzgünüz",
    "We urgently need water and food at the camp",
]


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class Classifier:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "labels_thresholds.json").read_text(encoding="utf-8"))
        self.labels = meta["labels"]
        self.thr = np.asarray(meta["thresholds"], dtype=float)
        self.margin = float(meta.get("uncertain_logit_margin", DEFAULT_MARGIN))   # eski "uncertain_margin" (olasılık) okunmaz
        self.margin_from_data = "uncertain_logit_margin" in meta
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE).eval()

    @torch.no_grad()
    def proba(self, text):
        enc = self.tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        return torch.sigmoid(self.model(**enc).logits.float())[0].cpu().numpy()

    def decide(self, text, margin):
        """Dönüş: (olasılık sözlüğü, karar metni (markdown), etiket tablosu)"""
        text = (text or "").strip()
        if not text:
            return {}, "Bir mesaj yazın.", []
        p = self.proba(text)
        uncertain = np.abs(logit(p) - logit(self.thr)) < margin
        positive = p >= self.thr

        table = [[NAMES.get(l, l), round(float(p[j]), 3), round(float(self.thr[j]), 2),
                  "Belirsiz" if uncertain[j] else ("Var" if positive[j] else "Yok")]
                 for j, l in enumerate(self.labels)]
        needs = [NAMES[l] for j, l in enumerate(self.labels) if l != RELEVANT and positive[j]]
        rel = self.labels.index(RELEVANT)

        lines = []
        if uncertain.any():
            reasons = ", ".join(f"{NAMES[l]} ({p[j]:.2f}, eşik {self.thr[j]:.2f})"
                                for j, l in enumerate(self.labels) if uncertain[j])
            lines.append(f"### ⚠️ Emin değilim: insan incelemesine yönlendirin\nEşiğe çok yakın: {reasons}")
        else:
            lines.append("### ✅ Otomatik karar")
        if not positive[rel] and not needs:
            lines.append("**Yardım talebi gibi görünmüyor.**")
        elif needs:
            lines.append("**Tespit edilen ihtiyaçlar:** " + ", ".join(needs))
        else:
            lines.append("**Yardımla ilgili, ama belirli bir kategori bulunamadı.**")
        return {NAMES.get(l, l): float(p[j]) for j, l in enumerate(self.labels)}, "\n\n".join(lines), table


def build(clf):
    with gr.Blocks(title="Afet mesajı sınıflandırma") as demo:
        gr.Markdown(
            "# Afet mesajı → yardım kategorisi\n"
            "Model: XLM-R, önce İngilizce afet mesajlarıyla (Appen), sonra 2023 Kahramanmaraş depremi Türkçe "
            "mesajlarıyla ince ayarlandı. Bir mesajda birden fazla ihtiyaç olabilir.\n\n"
            "*Ders projesi demosudur; gerçek bir afette tek başına karar aracı olarak kullanılmamalıdır.*")
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Mesaj", lines=4, placeholder="Örn. Enkaz altında kalanlar var, ekip lazım")
                margin = gr.Slider(0.0, 4.0, value=clf.margin, step=0.25, label="'Emin değilim' payı δ (log-odds)",
                                   info=("Bir olasılık karar eşiğine log-odds ölçeğinde δ'dan yakınsa mesaj insana "
                                         "yönlendirilir; δ büyüdükçe daha çok mesaj insana gider. "
                                         + ("Varsayılan değer Türkçe val setinde seçildi." if clf.margin_from_data
                                            else "Varsayılan değer elle verildi (src/uncertainty.py çalıştırılmadı).")))
                button = gr.Button("Sınıflandır", variant="primary")
                gr.Examples(EXAMPLES, inputs=text)
            with gr.Column():
                decision = gr.Markdown()
                probs = gr.Label(label="Olasılıklar", num_top_classes=len(clf.labels))
        table = gr.Dataframe(headers=["Kategori", "Olasılık", "Eşik", "Karar"], label="Etiket bazında karar",
                             interactive=False)
        outputs = [probs, decision, table]
        button.click(clf.decide, inputs=[text, margin], outputs=outputs)
        text.submit(clf.decide, inputs=[text, margin], outputs=outputs)
        margin.change(clf.decide, inputs=[text, margin], outputs=outputs)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/xlmr_from_appen_turkish")
    ap.add_argument("--share", action="store_true", help="paylaşılabilir genel bağlantı (Colab'da gerekli)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    clf = Classifier(args.model_dir)
    print(f"Model yüklendi: {args.model_dir} | cihaz: {DEVICE} | δ = {clf.margin}")
    build(clf).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
