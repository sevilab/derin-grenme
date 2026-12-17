# Proje: Derin Öğrenme ile Afet Mesajlarının Yardım Kategorilerine Göre Sınıflandırılması

Derin öğrenme dersi dönem projesi (iki kişilik ekip). Amaç: afet sırasında yazılan bir mesajın hangi
yardım kategorisine girdiğini (su, yiyecek, barınak, tıbbi yardım, arama-kurtarma vb.) otomatik bulan
modeller geliştirmek, karşılaştırmak ve sonunda mesajı yazınca kategoriyi + güven skorunu gösteren bir
uygulama yapmak.

## Ödev şartları (hocanın istekleri)
1. **En az 4 derin öğrenme algoritması** kullanılacak (TF-IDF + lojistik regresyon taban model, DL sayılmaz).
2. **Bir tane kendi CNN ağımızı** sıfırdan tasarlayacağız (hazır model değil, katmanları biz kuruyoruz).
3. Veri seti bulunup üzerinde çalışılacak.
4. **Literatürde bulunmamış bir nokta** eklenecek (karmaşık olmak zorunda değil).

## Planlanan modeller
| # | Model | Veri | Not |
|---|---|---|---|
| 0 | TF-IDF + Lojistik Regresyon | Appen, HumAID | Taban model (DL değil, karşılaştırma için) |
| 1 | **Kendi TextCNN ağımız** | Appen, HumAID | PyTorch'ta sıfırdan; paralel kernel boyutları (2,3,4,5), max-pool, dropout, sigmoid çıkış. Küçük ablasyon (tek kernel vs çoklu kernel) |
| 2 | BiLSTM | Appen, HumAID | |
| 3 | CNN-BiLSTM hibrit | Appen | |
| 4 | DistilBERT (veya bert-base-uncased) | Appen, HumAID | İnce ayar |
| 5 | XLM-RoBERTa (xlm-roberta-base) | Appen -> Türkçe | Çok dilli aktarım |

## Bulunmamış nokta (katkımız)
**İngilizce afet verisiyle (Appen) eğitilen XLM-R modelinin, hiç Türkçe örnek görmeden 2023 Kahramanmaraş
depremi Türkçe mesajlarındaki yardım ihtiyaçlarını ne kadar doğru bulduğu.**
- Appen kategorileri ile Türkçe setin kategorileri 8 ortak yardım sınıfında birleştirildi (aşağıdaki tablo).
- Önce zero-shot test, sonra 100 / 500 / tüm Türkçe örneklerle ince ayar -> öğrenme eğrisi.
- Küçük ek: uygulamada "emin değilim" eşiği (güven düşükse insan incelemesine yönlendir).

## Ortam
- İki kişilik ekip, iki bilgisayar; ikisi de VS Code + Claude Code kullanıyor. Kod GitHub'da paylaşılır
  (`sevilab/derin-grenme`), her iki bilgisayarda da repodan çekilip ek ayar yapmadan çalışabilmeli.
- Tüm derin öğrenme modelleri (TextCNN, LSTM, BERT, XLM-R) Google Colab'da (T4 GPU) eğitilir; yerelde yalnızca taban model.
  Kod GitHub'dan (`derin-grenme` reposu) Colab'a çekilir, sonuçlar ve modeller Drive'daki `afet_projesi/` klasörüne kaydedilir.
- Kullanıcı "yap" demeden sonraki yol haritası adımına geçilmez.
- Kütüphaneler: pandas, scikit-learn, iterative-stratification, torch, transformers, datasets, evaluate,
  accelerate, matplotlib, seaborn, gradio.
- Sabit tohum: `SEED = 42`.
- Yerel ortamlar (komut verirken hangi bilgisayarda olunduğuna bak):
  | | Windows bilgisayar | Mac bilgisayar |
  |---|---|---|
  | Sanal ortam | `.venv` (Python 3.11) | `venv` (Python 3.13) |
  | Çalıştırma | `.\.venv\Scripts\python.exe -m src.baseline_tfidf` | `venv/bin/python -m src.baseline_tfidf` |
  | Kurulum | `py -3.11 -m venv .venv` + `pip install -r requirements.txt` | `python3 -m venv venv` + `venv/bin/pip install -r requirements.txt` |
  Windows'ta `python` komutu PATH'te yok. Mac'teki Python 3.13 ve yeni kütüphane sürümleri (pandas 3.x) ile kod henüz
  denenmedi; sorun çıkarsa iki ortamda da çalışan çözüm seçilmeli. Colab sürümleri belirleyici ortamdır.
- Yalnızca kod repoya girer: `data/`, `reports/`, `models/`, sanal ortamlar ve GloVe dosyaları yerelde/Drive'da kalır.
  Bir bilgisayarda veri yoksa önce `download_data.py` + `prepare_data.py` çalıştırılır.
- `src/` içindeki betikler proje kökünden modül olarak çalıştırılır (`python -m src.<betik>`).
- Kod tercihi: her adımda **tam, çalışır halde dosyalar** (kısmi diff değil), adım adım ilerleme.

## Klasör yapısı
```
download_data.py      # HF'den 4 veri setini indirir -> data/raw
prepare_data.py       # temizlik + bölme -> data/processed
data/raw/             # ham CSV'ler
data/processed/       # modellere hazır veriler
notebooks/  src/  models/  app/  reports/   # sonraki adımlarda doldurulacak
```

## Veri setleri ve kararlar
| Veri seti | Kaynak (Hugging Face) | Kullanım |
|---|---|---|
| Appen Disaster Response Messages | community-datasets/disaster_response_messages | **Ana set**, çok etiketli |
| HumAID (event-type) | QCRI/HumAID-event-type (earthquake/fire/flood/hurricane) | Afet türleri arası genelleme |
| Türkçe deprem-ml intent | deprem-private/intent_train_v13_anonymized | Türkçe test / aktarım (katkımız) |
| CrisisBench (humanitarian) | QCRI/CrisisBench-all-lang | İndirildi, **ana deneylerden çıkarıldı** |
| ctoraman/deprem-tweet-dataset | (avaapm/deprem) | **Kullanılmıyor**: sadece tweet ID var, metin yok |

**CrisisBench neden çıkarıldı:** 141.533 tweetin 7.425'i Appen ile birebir aynı (drd-figureeight kaynağı);
etiketlerin %69'u not_humanitarian/other_relevant_information; su/yiyecek gibi ihtiyaç sınıfları yok;
Boston bombalaması gibi doğal afet olmayan olaylar içeriyor. HumAID aynı soruyu daha temiz cevaplıyor.
Raporda "incelendi, neden kullanılmadı" olarak anlatılacak; zaman kalırsa ek deney.

### Veri kusurları ve uygulanan temizlik (prepare_data.py)
**Appen** (ham 26.248 mesaj; train/val/test hazır bölünmüş):
- `related=2` (193 satır, "belki") -> 1 yapıldı.
- `PII`, `child_alone` (hiç pozitif yok) ve `offer` (119 pozitifin tamamı test setinde, train'de 0) çıkarıldı -> **34 etiket**.
- Boş/tekrar eden mesajlar silindi; val/test ile çakışan 15 mesaj train'den çıkarıldı (sızıntı önleme).
- Metinlerin yarısı haber türünde (news 13.068, direct 10.782, social 2.398).
- Uzunluk: ortanca 21 kelime, en fazla 1.686 -> CNN/LSTM için max_len 64 token, BERT için 128.
- Seyrek etiketler (shops 99, tools 140 vb. train'de) makro-F1'i düşürür, raporda belirtilecek.

**HumAID** (76.484 tweet): tekrar yok. `missing_or_found_people` deprem alt kümesinde hiç yok ve diğerlerinde
çok az -> çıkarıldı, **9 ortak sınıf**. Kasırga verisi (~45 bin) diğer üç türün toplamından büyük.
Deney düzeni: "birini dışarıda bırak" (3 afet türüyle eğit, 4.'sünde test et, her tür için tekrarla).

**Türkçe deprem-ml** (ham 8.112 mesaj, sadece train bölümü vardı):
- Çok etiketli liste CSV'ye numpy formatında yazılmış (`"['Barınma' 'Isinma']"`, virgülsüz) -> regex ile ayrıştırılıyor
  (`re.findall(r"'([^']+)'", s)`). `ast.literal_eval` KULLANMA, etiketleri birleştirip bozuyor.
- Kişisel veri: 3.484 mesajda cep telefonu vardı -> `[TEL]` ile maskelendi (sonrasında 0). İsimler zaten `[MASK]`.
- Tuvalet (33) ve Cenaze (16) çok az -> çıkarıldı. "Alakasız" başka etiketle birlikteyse Alakasız silindi.
- Tekrarlar silindi -> 7.993 mesaj.
- Test seti sadece etiket güveni 1.0 olan mesajlardan; bölme MultilabelStratifiedShuffleSplit ile (%70/%15/%15).

### Ortak yardım sınıfları (Appen <-> Türkçe eşlemesi)
| Ortak sınıf | Appen sütunları | Türkçe etiketler |
|---|---|---|
| arama_kurtarma | search_and_rescue | Enkaz Kaldirma, Arama Ekipmani |
| barinma | shelter | Barınma, Isinma (Appen'deki `cold` hava durumu etiketi olduğu için kullanılmadı) |
| gida | food | Yemek |
| su | water | Su |
| giysi | clothing | Giysi |
| saglik | medical_help, medical_products | Saglik |
| elektrik | electricity | Elektrik Kaynagi |
| ulasim | transport | Lojistik |
| ilgili (ikili) | related | Alakasız değilse 1 |

## data/processed çıktıları
| Dosya | Sütunlar | Train / Val / Test |
|---|---|---|
| appen/{train,val,test}.csv | text, genre, 34 etiket (0/1) | 20.962 / 2.566 / 2.618 |
| appen_common/{train,val,test}.csv | text, 8 ortak sınıf, ilgili | 20.962 / 2.566 / 2.618 |
| humaid/{earthquake,fire,flood,hurricane}/{train,val,test}.csv | text, label (9 sınıf, string) | toplam 53.281 / 7.757 / 15.088 |
| turkish/{train,val,test}.csv | text, 10 Türkçe etiket, 8 ortak sınıf, ilgili, min_conf | 5.595 / 1.199 / 1.199 |
| labels.json | tüm etiket listeleri ve eşlemeler | |
| summary.txt | özet istatistikler (rapora girecek) | |

Türkçe orijinal etiket sütunları: enkaz_kaldirma, arama_ekipmani, barinma_tr, isinma, yemek, su_tr, giysi_tr,
saglik_tr, elektrik_kaynagi, lojistik.

## Ortak kod (src/)
- `src/data.py`: `load_multilabel("appen" | "appen_common" | "turkish")`, `load_humaid(test_event)`, `subsample(split, n)`.
  Türkçe varsayılan etiketleri 8 ortak + ilgili (Appen ile aynı sıra); orijinal 10 etiket için `labels=TR_NATIVE`.
- `src/evaluate.py`: `tune_thresholds` (her etiket için val'de F1'i en büyük eşik), `multilabel_report`,
  `multiclass_report`, `save_results(res, model, dataset, setting, ...)`. Makro-F1 yalnızca testte pozitifi olan etiketler üzerinden.
  Çıktılar: `reports/results_summary.csv` (her koşu tek satır; aynı model+veri+ayar tekrar koşulunca güncellenir),
  `reports/results/*.json` (etiket bazlı), `reports/preds/*.npy` (test olasılıkları).
- Her yeni model bu iki dosyayı kullanmalı; setting adları: `thr0.5`, `tuned_thr`, `tr_n{100,500,all}_...`,
  `zeroshot_from_appen_...`, `in_domain`, `loeo_{olay}`.

- `src/train_utils.py`: sıfırdan eğitilen PyTorch modellerinin ortak kodu (`Vocab`, `train_model` erken durdurmalı, `predict_proba`).
  BiLSTM ve CNN-BiLSTM de bunu kullanmalı. En iyi epoch val'e göre seçilir (Appen: makro ortalama kesinlik, HumAID: makro-F1).
- `src/textcnn.py`: kendi TextCNN ağımız; `--exp appen | ablation | humaid`. Ablasyonda toplam filtre sayısı sabit (400), 3 tohum
  -> `reports/textcnn_ablation.csv`. Notebook: `notebooks/03_textcnn_colab.ipynb`.
  `--emb glove`: Embedding GloVe Twitter 200d ile başlar (eğitimde güncellenir), sonuçlar `textcnn_glove` model adıyla kaydedilir.
  Katmanlar, tohum ve eğitim ayarları rastgele sürümle aynı. Notebook: `notebooks/03b_textcnn_glove_colab.ipynb`.
- `src/bilstm.py`: BiLSTM ve CNN-BiLSTM (`--model bilstm | cnn_bilstm`, `--exp appen | humaid`). GloVe ile başlar
  (`--emb random` yalnızca test için, `_random` ekiyle kaydedilir). BiLSTM: Embedding -> BiLSTM(2x128, paketlenmiş, dolgu okunmaz)
  -> dolgu hariç max-pool -> Linear. CNN-BiLSTM: araya Conv1d(128 filtre, kernel 3) girer; kernel 3 literatürden seçildi
  (ablasyondaki k=2 üstünlüğü test setinden geldiği için kullanılmadı). Eğitim ayarları TextCNN ile aynı.
  Notebook: `notebooks/04_bilstm_colab.ipynb` (`BRANCH` ayarı: kod `main`'e birleşene kadar `meltem`).
- `src/transformer.py`: önceden eğitilmiş transformer ince ayarı, `--model distilbert | xlmr`.
  Kendi eğitim döngüsü (Trainer yok): AdamW (lr DistilBERT 5e-5, XLM-R 2e-5), %10 ısınma + doğrusal azalma, max_len 128,
  fp16, dinamik dolgu; en iyi epoch `train_utils.val_score` ile (sıfırdan modellerle aynı ölçüt). İngilizce: batch 32,
  en fazla 4 epoch, sabır 2. transformers 4.x (Colab) ve 5.x (Mac) ile çalışır; sürüme özel API yok.
  Deneyler: `appen`, `humaid` (`--test-event` ile tek ayar), `transfer` ve `turkish` (yalnızca xlmr):
  - `transfer`: appen_common ile İngilizce eğit -> appen_common test + Türkçe test zero-shot
    (`turkish / zeroshot_from_appen_*`, eşik İngilizce val'de). Model `models/xlmr_appen_common/`.
  - `turkish --init pretrained` (model adı `xlmr`) veya `--init models/xlmr_appen_common` (`xlmr_from_appen`):
    Türkçe n=100/500/tümü (`--tr-size`), setting `tr_n{100,500,all}_*`, eşik Türkçe val'de. Batch 16, sabır 3,
    en fazla epoch n=100 -> 20, 500 -> 30, tümü -> 15 (ilk koşuda 20/10/5 idi, yetersiz kaldı).
  - Tek tohum (42); n=100/500 alt örneklemi `subsample` ile taban modelinkiyle aynı.
  Modeller `save_pretrained` + `labels_thresholds.json` (Gradio için). Notebook'lar: `05_distilbert_colab.ipynb`,
  `06_xlmr_colab.ipynb` (deney 1-3 + öğrenme eğrisi grafiği `reports/figures/learning_curve_tr.png`).
- `src/uncertainty.py`: "emin değilim" payı δ. Mesaj, herhangi bir etiketin olasılığı eşiğe **log-odds ölçeğinde** δ'dan yakınsa
  (|logit(p) - logit(t)| < δ) insana yönlendirilir. İlk sürüm olasılık farkı kullanıyordu (|p - t| < δ): düşük eşikli
  etiketlerde (t = 0,10) p = 0,001 gibi emin "yok"ları da belirsiz sayıyordu; gerçek modelde kapsama δ=0,1'de %96 -> %73
  sıçradı, δ=0,3'te sıfıra düştü, insana gidenlerin %81'i zaten doğruydu. O sürümün test sonucu (δ=0,2): %67,4 otomatik,
  tam doğruluk 0,950 (tümüne karar 0,904). Log-odds sürümü bunu düzeltmek için; json anahtarı `uncertain_logit_margin`. δ Türkçe **val**'de seçilir: otomatik kararların tam doğruluğu (9 etiketin hepsi doğru) >= `--target` (0,90)
  olan en küçük δ; tutmazsa uyarı + kapsama >= %50 olanlar içinde en iyisi. δ modelin `labels_thresholds.json`'ına
  `uncertain_logit_margin` olarak yazılır. Not: Türkçe val'de tam doğruluk (0,851) testten (0,904) düşük, çünkü test seti
  yalnızca etiket güveni 1,0 olan mesajlardan; val'de seçilen δ teste göre temkinli kalır. Çıktılar: `reports/uncertainty_tr.csv`, `reports/figures/uncertainty_tr.png`.
- `app/app.py`: Gradio uygulaması (`python -m app.app --model-dir models/xlmr_from_appen_turkish [--share]`). Olasılıklar,
  etiket bazlı karar tablosu (Var/Yok/Belirsiz), "emin değilim -> insan incelemesi" uyarısı, δ kaydırıcısı, uydurma örnek
  mesajlar (gerçek veri/kişisel bilgi yok). Gradio 4-6 ortak API'si. Notebook: `notebooks/07_app_colab.ipynb`.
- `src/embeddings.py`: GloVe indirme (795 MB, `data/embeddings/`, repoya girmez) ve kelime dağarcığına eşleme (`glove_matrix`).

## Taban model sonuçları (TF-IDF + LR, test seti)
| Deney | mikro-F1 | makro-F1 |
|---|---|---|
| Appen 34 etiket (ayarlı eşik) | 0,731 | 0,548 |
| Appen ortak 8+ilgili (ayarlı eşik) | 0,838 | 0,680 |
| Appen -> Türkçe zero-shot (ayarlı eşik) | 0,581 | **0,100** (mikro sadece `ilgili`den geliyor) |
| Türkçe içi, n=100 / 500 / tümü (ayarlı eşik) | 0,819 / 0,869 / 0,939 | 0,462 / 0,613 / 0,829 |
| HumAID afet içi (9 sınıf) | acc 0,748 | 0,721 |
| HumAID LOEO deprem / yangın / sel / kasırga | acc 0,738 / 0,731 / 0,672 / 0,653 | 0,666 / 0,656 / 0,576 / 0,632 |

Yorum: sözcük tabanlı model diller arası aktarım yapamıyor (zero-shot makro-F1 ≈ 0,10) -> XLM-R'ın aşması gereken alt sınır.
Afet türü eğitimde yokken makro-F1 1,6-8,5 puan düşüyor (aynı afetin testinde, afet içi -> LOEO):
kasırga 0,717 -> 0,632 (-8,5), deprem 0,729 -> 0,666 (-6,3), sel 0,616 -> 0,576 (-4,0), yangın 0,672 -> 0,656 (-1,6).
En çok düşen kasırga, en düşük skorlu olan sel. Kasırga verinin yarısından fazlası olduğu için LOEO'da eğitim verisi de
çok azalıyor; düşüşün tamamı afet türü farkına bağlanamaz.

## TextCNN sonuçları (Colab T4, test seti; rastgele başlayan kelime vektörleri)
| Deney | TextCNN mikro / makro-F1 | TF-IDF+LR mikro / makro-F1 |
|---|---|---|
| Appen 34 etiket (ayarlı eşik, tohum 42) | 0,688 / 0,487 (*) | 0,731 / 0,548 |
| HumAID afet içi | 0,742 / 0,715 | 0,748 / 0,721 |
| HumAID LOEO deprem | 0,728 / 0,653 | 0,738 / 0,667 |
| HumAID LOEO yangın | 0,720 / 0,642 | 0,734 / 0,664 |
| HumAID LOEO sel | 0,640 / 0,562 | 0,671 / 0,574 |
| HumAID LOEO kasırga | 0,641 / 0,618 | 0,653 / 0,632 |

Ablasyon (Appen, toplam 400 filtre, 3 tohum, makro-F1 ort ± std): k=2 0,500 ± 0,011; k=3 0,484 ± 0,009; k=4 0,462 ± 0,006;
k=5 0,450 ± 0,011; 2+3+4+5 0,486 ± 0,011. Çoklu kernel en iyi tek kernelden iyi DEĞİL; kısa kernel daha iyi.
TextCNN taban modeli hiçbir deneyde geçemedi. Ablasyon skorları test setinden: kernel seçimi buna bakarak yapılmamalı, val kullanılmalı.
(*) İlk koşuda 0,683 / 0,471 idi; 3b sırasındaki `results_summary.csv` 0,6875 / 0,4869 gösterdi. Aynı tohumla fark GPU'daki
deterministik olmayan işlemlerden geliyor olabilir; raporda tek koşunun ~±0,015 oynayabileceği belirtilmeli (ablasyon std ≈ 0,01).

### TextCNN + GloVe (3b, Appen 34 etiket, tohum 42)
| | val makro kesinlik (model seçimi) | test mikro / makro-F1, eşik 0,5 | test mikro / makro-F1, ayarlı eşik |
|---|---|---|---|
| TextCNN (rastgele) | 0,415 (epoch 12) | 0,721 / 0,423 | 0,688 / 0,487 |
| **TextCNN + GloVe** | **0,466 (epoch 7)** | **0,756 / 0,465** | 0,718 / 0,525 |
| TF-IDF + LR | — | 0,722 / 0,419 | **0,731 / 0,548** |

GloVe kapsaması: kelime dağarcığının %89,7'si, train'deki geçişlerin %98,8'i.
**Karar: GloVe kullanılacak** (val'de +0,05, ablasyondaki tohum std'sinin ~5 katı). BiLSTM ve CNN-BiLSTM de GloVe ile başlar;
karşılaştırmada ana TextCNN sonucu `textcnn_glove` olur, rastgele sürüm "GloVe'un katkısı" olarak raporlanır.
GloVe ayarlı eşikte tabanı hâlâ geçemiyor (0,525 < 0,548) ama eşik 0,5'te mikro ve makro'da geçiyor.
En çok kazanan: other_weather, fire, transport, military (+0,15-0,17). Düşenler az örnekli etiketler: missing_people (15 pozitif,
0,640 -> 0,417), search_and_rescue (27), aid_centers (15); bu kadar az örnekte tek tohum güvenilir değil.
`search_and_rescue` Türkçe aktarımda ortak sınıf (arama_kurtarma) olduğu için bu düşüş XLM-R aşamasında akılda tutulmalı.
HumAID + GloVe henüz koşulmadı (karar için gerekli değil; tablo tamamlığı için istenirse koşulur).

## BiLSTM ve CNN-BiLSTM sonuçları (Adım 4, Colab T4, Appen 34 etiket, GloVe, tohum 42)
| Model | val makro kesinlik (epoch) | parametre | test mikro / makro-F1, eşik 0,5 | test mikro / makro-F1, ayarlı eşik |
|---|---|---|---|---|
| TF-IDF + LR | — | — | 0,722 / 0,419 | **0,731 / 0,548** |
| TextCNN (rastgele) | 0,415 (12/15) | 3,28 M | 0,721 / 0,423 | 0,688 / 0,487 |
| **TextCNN + GloVe** | **0,466** (7/10) | 3,28 M | **0,756 / 0,465** | 0,718 / 0,525 |
| BiLSTM + GloVe | 0,445 (12/15) | 3,33 M | 0,743 / 0,437 | 0,715 / 0,495 |
| CNN-BiLSTM + GloVe | 0,434 (**20/20**) | 3,33 M | 0,732 / 0,412 | 0,708 / 0,485 |

- Sıfırdan modeller arasında en iyisi val'de de testte de TextCNN + GloVe. Sıralı okuma (LSTM) ve hibrit katkı sağlamadı:
  mesajlar kısa ve anahtar kelimeye dayalı (food, water, earthquake); 2-5 kelimelik kalıplar yetiyor, ~21 bin örnek
  3,3 M parametreli LSTM için az.
- Taban modelle fark tamamen seyrek etiketlerden geliyor (ayarlı eşik, etiket F1 ortalaması):
  testte >=100 pozitifli 18 etiket: TF-IDF 0,669, TextCNN+GloVe **0,684**, BiLSTM 0,669, CNN-BiLSTM 0,657;
  <100 pozitifli 16 etiket: TF-IDF **0,412**, TextCNN+GloVe 0,346, BiLSTM 0,300, CNN-BiLSTM 0,291
  (<30 pozitifli 8 etikette TF-IDF 0,303, BiLSTM 0,126). Yani DL modelleri sık etiketlerde tabana eşit/üstün,
  az örnekli etiketleri (missing_people, hospitals, aid_centers, search_and_rescue) öğrenemiyor. Bu etiketlerde test
  pozitifi 11-27; tek tohumla gürültülü.
- CNN-BiLSTM 20 epoch'un sonuna kadar iyileşmeye devam etti (erken durdurma tetiklenmedi) -> yakınsamamış olabilir.
  `--epochs 40` ile yeniden koşmak adil: diğer modeller sabır=3 ile 20'den önce durdu, üst sınır onları etkilemezdi.
- Ortak Türkçe sınıflarla ilgili: search_and_rescue tüm DL modellerinde zayıf (0,18-0,28; TF-IDF 0,48).

### BiLSTM + GloVe, HumAID (9 sınıf, test)
| Ayar | BiLSTM acc / makro-F1 | TF-IDF+LR acc / makro-F1 | makro-F1 farkı |
|---|---|---|---|
| Afet içi | 0,765 / 0,740 | 0,748 / 0,721 | +1,9 |
| LOEO deprem | 0,803 / 0,718 | 0,738 / 0,667 | +5,1 |
| LOEO yangın | 0,767 / 0,703 | 0,734 / 0,664 | +3,9 |
| LOEO sel | 0,692 / 0,627 | 0,671 / 0,574 | +5,3 |
| LOEO kasırga | 0,697 / 0,672 | 0,653 / 0,632 | +4,0 |

**Tabanı tüm ayarlarda geçen ilk model.** Avantaj, afet türü eğitimde yokken (LOEO, +3,9-5,3) afet içinden (+1,9) büyük:
GloVe + sıralı okuma, görülmemiş afetin kelimelerine TF-IDF'ten iyi genelliyor. Appen'in tersine HumAID'de LSTM işe
yarıyor: tek etiketli, sınıf başına çok örnek (53 bin), tweet dili GloVe Twitter ile uyumlu, seyrek etiket sorunu yok.

## DistilBERT sonuçları (Adım 5, Colab T4, Appen 34 etiket, tohum 42)
| Model | val makro kesinlik (epoch) | test mikro / makro-F1, eşik 0,5 | test mikro / makro-F1, ayarlı eşik |
|---|---|---|---|
| TF-IDF + LR | — | 0,722 / 0,419 | 0,731 / 0,548 |
| TextCNN + GloVe | 0,466 (7/10) | 0,756 / 0,465 | 0,718 / 0,525 |
| BiLSTM + GloVe | 0,445 (12/15) | 0,743 / 0,437 | 0,715 / 0,495 |
| **DistilBERT** | **0,493** (3/4) | **0,778 / 0,475** | **0,756 / 0,551** |

Etiket F1 ortalaması, testteki pozitif sayısına göre (ayarlı eşik):
| Grup | TF-IDF | TextCNN+GloVe | BiLSTM | CNN-BiLSTM | DistilBERT |
|---|---|---|---|---|---|
| >=100 pozitif (18 etiket) | 0,669 | 0,684 | 0,669 | 0,657 | **0,713** |
| 30-99 (8) | 0,522 | 0,490 | 0,474 | 0,444 | **0,538** |
| <30 (8) | **0,303** | 0,202 | 0,126 | 0,137 | 0,201 |

- Appen'de val ve testte en iyi model; mikro-F1'de tabanı açık farkla (+2,5 puan) geçiyor. Makro-F1'deki fark (+0,3) tek
  tohumun oynama payı (~±1,5) içinde: makroda "tabanla başa baş" denmeli, "geçti" denmemeli.
- Önceden eğitim sık ve orta sıklıktaki etiketlerde açık kazanç sağlıyor, ama <30 pozitifli etiketlerde
  (missing_people, aid_centers, search_and_rescue, hospitals) TF-IDF hâlâ en iyisi: hiçbir DL modeli bu kadar az örnekten
  öğrenemedi. Makro-F1'i aşağı çeken asıl sorun bu; raporda "sınırlılıklar" bölümüne girecek.
- search_and_rescue: DistilBERT 0,362 (diğer DL modelleri 0,18-0,28, TF-IDF 0,478). Türkçe ortak sınıf arama_kurtarma'ya denk geliyor.
- HumAID DistilBERT henüz koşulmadı (notebook 7-8. bölüm).

## XLM-R sonuçları: İngilizce -> Türkçe aktarım (Adım 6, katkımız; Colab T4, tohum 42, 8 ortak + ilgili)
Kaynak dilde (Appen ortak, İngilizce test, ayarlı eşik): XLM-R mikro/makro-F1 0,859 / 0,725; TF-IDF 0,839 / 0,683.

Türkçe test, makro-F1 (ayarlı eşik) [makro ROC-AUC]. Tüm XLM-R koşuları erken durdurmayla, epoch sınırına gelmeden durdu:
| Türkçe eğitim örneği | TF-IDF + LR | XLM-R (yalnızca TR) | **XLM-R (EN -> TR)** | EN->TR - yalnızca TR |
|---|---|---|---|---|
| 0 (zero-shot) | 0,100 [0,494] | — | **0,301** [0,744] | — |
| 100 | 0,462 [0,843] | 0,266 [0,624] | **0,585** [0,856] | +31,9 |
| 500 | 0,613 [0,937] | 0,517 [0,857] | **0,751** [0,938] | +23,4 |
| tümü (5.595) | 0,829 [0,990] | 0,880 [0,990] | **0,909** [0,995] | +2,9 |
Mikro-F1 (ayarlı eşik): TF-IDF 0,581 / 0,819 / 0,869 / 0,939; XLM-R TR — / 0,403 / 0,802 / 0,954;
EN->TR 0,623 / 0,844 / 0,906 / 0,959. Eşik 0,5 ile makro-F1: TF-IDF 0,098 / 0,241 / 0,402 / 0,669;
XLM-R TR — / 0,167 / 0,404 / 0,881; EN->TR 0,296 / 0,550 / 0,751 / 0,903. Grafik: `reports/figures/learning_curve_tr.png` (Drive).

Bulgular:
1. **Ana bulgu: İngilizce afet verisi, Türkçe veri azken çok değerli.** EN->TR'nin yalnızca-TR'ye üstünlüğü veri azaldıkça büyüyor
   (tümü +2,9, 500 +23,4, 100 +31,9). EN->TR 100 örnekle (0,585) yalnızca-TR'nin 500 örnekle aldığını (0,517) geçiyor
   (5 kat az Türkçe veri). Afetin ilk günlerinde az etiketli veri olur: pratik anlamı bu.
2. Veri bolken fark küçük ama aynı yönde (+2,9 makro-F1, AUC 0,995 vs 0,990); tek tohumla "biraz daha iyi" denmeli.
   Yeterli veriyle yalnızca-TR XLM-R da TF-IDF'i geçiyor (0,880 vs 0,829).
3. **Zero-shot aktarım var ama tek başına yetmiyor:** makro-F1 0,30 (TF-IDF'in 3 katı), AUC 0,74 (TF-IDF 0,49 = rastgele).
   İyi aktarılan: su 0,50, gida 0,48, saglik 0,37, ilgili 0,91. **arama_kurtarma 0,04** (testte 607 pozitif, en büyük sınıf):
   Appen'de search_and_rescue seyrek (İngilizce testte bile zayıf) ve Türkçe mesajlar "enkaz altında + adres" kalıbında,
   Appen'deki kavramdan farklı. Depremin ana ihtiyacını zero-shot model kaçırıyor -> raporda tartışılacak.
4. **Yalnızca-TR XLM-R 100 örnekle öğrenemiyor** (18 epoch boyunca val 0,22 -> 0,25; TF-IDF'in de altında). 278 M parametre
   az veriyle sıfır başlangıçlı sınıflandırma katmanını eğitemiyor; İngilizce ön eğitim bu sorunu kaldırıyor.
   (Sınırlılık: lr 2e-5 sabit, n=100 için lr araması yapılmadı.)
5. **Kalibrasyon:** EN->TR'de eşik 0,5 ile ayarlı eşik her boyutta neredeyse aynı (0,550/0,585, 0,751/0,751, 0,903/0,909);
   TF-IDF eşik ayarına çok bağımlı (n=100: 0,241 / 0,462). Olasılıklar güvenilir -> Gradio "emin değilim" eşiği için EN->TR modeli.
6. **Yöntem notu (raporda şeffaflık için):** İlk koşuda epoch sınırı 20/10/5 idi; yalnızca-TR model n=500 (10/10) ve tümünde (5/5)
   sınıra takılıp hâlâ iyileşiyordu, bu yüzden EN->TR'nin üstünlüğü olduğundan büyük görünüyordu (tümünde 0,626 vs 0,891).
   Sınırlar 20/30/15'e çıkarıldı, n=500 ve tümü iki model için de yeniden eğitildi; yukarıdaki tablo yeni sonuçlar.
7. Tek tohum; n=100/500'de alt örneklem ve başlangıç değişkenliği büyük olabilir (isteğe bağlı: 3 tohum).

## "Emin değilim" eşiği sonuçları (Adım 7, XLM-R EN -> TR, Türkçe; log-odds kuralı)
δ Türkçe val'de seçildi: **δ = 1,5** (val'de otomatik kararların tam doğruluğu 0,903 >= hedef 0,90). Test seti:
| | Tümüne karar (δ=0) | Eski kural (olasılık farkı, δ=0,2) | **Log-odds kuralı (δ=1,5)** |
|---|---|---|---|
| Otomatik karar verilen mesaj | %100 | %67,4 | **%88,7** |
| Otomatik kararların tam doğruluğu (9 etiketin hepsi) | 0,904 | 0,950 | **0,951** |
| İnsana gidenlerin tam doğruluğu | — | 0,808 | **0,537** |
- Log-odds kuralı aynı doğrulukta (%95) 21 puan daha fazla mesaja otomatik karar veriyor (insana giden iş %33 -> %11).
- İnsana giden %11,3, tüm hataların %55'ini içeriyor (toplam hata %9,6; insana gidenlerde 0,113 x 0,463 = %5,2):
  uyarı zor mesajları gerçekten ayıklıyor. Eski kuralda insana gidenlerin %81'i zaten doğruydu.
- Kapsama δ ile düzgün azalıyor (0,25 -> %97,7; 1,5 -> %88,7; 3 -> %78,4; 4 -> %56,4); doğruluk 0,904 -> 0,988.
- Val (0,851) testten (0,904) düşük: test yalnızca etiket güveni 1,0 olan mesajlar. δ val'de seçildi, testte tuttu.
- Grafik: `reports/figures/uncertainty_tr.png`, tablo: `reports/uncertainty_tr.csv` (Drive).

## Uygulama denemesi (Adım 7, Colab CPU, gerçek model) ve kısayol öğrenme bulgusu
- İngilizce "We urgently need water and food at the camp": Su 0,99, Gıda 0,98, Barınma 0,96 (eşik 0,90 -> belirsiz,
  "emin değilim" çıktı). Model İngilizceyi unutmamış; "camp" Appen'de barınmayla birlikte geçiyor.
- **Türkçe "Mahallede içme suyu ve bebek maması bitti" (7 kelime): Su 0,03, Gıda 0,14, ilgili 0,11 -> "yardım talebi değil"
  (yanlış), ama "emin değilim" uyarısı çıktı (insana gider).** Neden (Türkçe train toplu istatistikleri): <=10 kelimelik
  mesajlar yalnızca 141 (%2,5) ve bunların ilgili oranı %21 (tüm sette %82); ilgili mesajların ortanca uzunluğu 28 kelime,
  ilgisizlerin 20. "su/suyu/içme" geçen mesajların %95'i ilgili, %73'ü su etiketli. -> Model "kısa mesaj = alakasız"
  kısayolunu öğrenmiş; eğitimden farklı biçimdeki mesajlarda yanılıyor (test makro-F1 0,909'a rağmen). Raporda
  sınırlılık + "emin değilim"in değerini gösteren örnek olarak anlatılacak. Doğrulama denemesi (sunumda canlı):
  aynı mesajın başına "[MASK] mahallesi [MASK] sokak no 5," eklenince sonuç değişmeli.

## Yol haritası
1. ✅ Veri indirme (download_data.py) ve hazırlık (prepare_data.py)
2. ✅ Taban model (`src/baseline_tfidf.py`) + ortak veri/değerlendirme kodu (`src/data.py`, `src/evaluate.py`)
3. ✅ Kendi TextCNN ağımız (Appen + HumAID), ablasyon: Colab'da eğitildi
   - 3b. ✅ TextCNN + GloVe (Appen) Colab'da eğitildi: val'de daha iyi -> **GloVe tüm sıfırdan modellerde kullanılacak**.
4. ✅ BiLSTM ve CNN-BiLSTM (Appen) + BiLSTM HumAID: Colab'da eğitildi. İsteğe bağlı: CNN-BiLSTM `--epochs 40`.
5. ✅ DistilBERT, Appen: Colab'da eğitildi (4. DL algoritması -> "en az 4" şartı tamam).
   DistilBERT HumAID (notebook 05, 7-8. bölüm): ödev şartı değil, **isteğe bağlı, en sona bırakıldı** (Colab GPU süresi
   XLM-R'a ayrıldı). Yapılmazsa raporda "zaman kısıtı nedeniyle DistilBERT yalnızca Appen'de" denir.
6. ✅ XLM-R: İngilizce -> Türkçe zero-shot + öğrenme eğrisi (Colab) — katkımız. "Bulunmamış nokta" şartı tamam.
   n=500 ve tümü yeni epoch sınırlarıyla yeniden eğitildi (tamam). İsteğe bağlı: n=100/500 için 3 tohum.
   Kaydedilen modeller (Drive `models/`): xlmr_appen_common, xlmr_turkish, xlmr_from_appen_turkish (Gradio için en iyisi).
7. Gradio uygulaması (kategori + güven skoru + "emin değilim" eşiği): kod hazır, δ analizi gerçek modelle yapıldı (δ = 1,5,
   Drive'daki modelin json'ına yazıldı). ✅ Uygulama Colab CPU'da gerçek modelle açıldı ve çalışıyor (Colab GPU kotası
   2026-12-17'de bitti; uygulama GPU gerektirmiyor). Kalan: rapor ve sunum.

## Lisans / etik notu
Tüm setler araştırma amaçlı, ticari olmayan lisanslı (CC BY-NC-SA / CC BY-NC); Türkçe setin lisansı belirtilmemiş.
Raporda kaynaklar belirtilecek. Rapor ve sunumda ham Türkçe mesaj gösterilirken adres/kişisel bilgi maskelenecek.
