"""
Uygulama için KURAL TABANLI yardımcılar: aciliyet önceliği, konum / adres ipucu, kişi sayısı, dil, önerilen ekip.

Bunlar makine öğrenmesi DEĞİL ve doğrulukları ölçülmedi: Türkçe veri setinde aciliyet veya konum etiketi yok, bu yüzden
öğrenilemez ve değerlendirilemez. Arayüzde ve raporda "kural tabanlı öneri" olarak sunulmalı. Yardım kategorilerini
model (XLM-R) bulur; buradaki kurallar yalnızca model çıktısını operasyonel bilgiyle (ne kadar acil, nerede, kaç kişi)
zenginleştirir.

Eşleştirme, Türkçe karakterler ASCII'ye indirgenmiş küçük harfli metinde yapılır ("KİŞİ", "kisi", "Kişi" aynı sayılır).
İndirgeme karakter sayısını korur, böylece bulunan parçalar özgün metinden aynı konumla kesilip gösterilir.
"""
import re

from prepare_data import LONG_DIGITS_RE, PHONE_RE

# ----------------------------------------------------------------------------
# Metin indirgeme (Türkçe büyük/küçük harf + aksan)
# ----------------------------------------------------------------------------
_FOLD = str.maketrans({"İ": "i", "I": "i", "ı": "i", "Ş": "s", "ş": "s", "Ğ": "g", "ğ": "g", "Ü": "u", "ü": "u",
                       "Ö": "o", "ö": "o", "Ç": "c", "ç": "c", "Â": "a", "â": "a", "Î": "i", "î": "i",
                       "Û": "u", "û": "u"})


def fold(text):
    """Türkçe'ye uygun küçük harf + ASCII; uzunluk değişmez (her karakter tek karaktere eşlenir)."""
    out = []
    for ch in str(text).translate(_FOLD):
        low = ch.lower()
        out.append(low if len(low) == 1 else ch)
    return "".join(out)


def _find(patterns, folded, original):
    """Desenlerin eşleştiği parçaları özgün metinden (metindeki sırayla, tekrarsız) döndürür."""
    spans = sorted({m.span() for p in patterns for m in p.finditer(folded)})
    seen, out = set(), []
    for a, b in spans:
        piece = original[a:b].strip(" .,;:")
        if piece and fold(piece) not in seen:
            seen.add(fold(piece))
            out.append(piece)
    return out


# ----------------------------------------------------------------------------
# Konum: 2023 depreminden etkilenen 11 il ve ilçeleri
# Sıradan kelimelerle karışan ilçe adları alınmadı (ör. Kale, Tut, Bahçe, Maden, Hani, Sur, Kulp, Merkez).
# ----------------------------------------------------------------------------
DISTRICTS = {
    "Kahramanmaraş": ["Afşin", "Andırın", "Çağlayancerit", "Dulkadiroğlu", "Ekinözü", "Elbistan", "Göksun", "Nurhak",
                      "Onikişubat", "Pazarcık", "Türkoğlu"],
    "Hatay": ["Altınözü", "Antakya", "Arsuz", "Belen", "Defne", "Dörtyol", "Erzin", "Hassa", "İskenderun", "Kırıkhan",
              "Kumlu", "Payas", "Reyhanlı", "Samandağ", "Yayladağı"],
    "Adıyaman": ["Besni", "Çelikhan", "Gerger", "Gölbaşı", "Kahta", "Samsat", "Sincik"],
    "Malatya": ["Akçadağ", "Arapgir", "Arguvan", "Battalgazi", "Darende", "Doğanşehir", "Doğanyol", "Hekimhan",
                "Kuluncak", "Pütürge", "Yazıhan", "Yeşilyurt"],
    "Gaziantep": ["Araban", "İslahiye", "Karkamış", "Nizip", "Nurdağı", "Oğuzeli", "Şahinbey", "Şehitkamil", "Yavuzeli"],
    "Osmaniye": ["Düziçi", "Hasanbeyli", "Kadirli", "Sumbas", "Toprakkale"],
    "Kilis": ["Elbeyli", "Musabeyli", "Polateli"],
    "Diyarbakır": ["Bismil", "Çermik", "Çüngüş", "Dicle", "Eğil", "Ergani", "Hazro", "Kayapınar", "Kocaköy", "Silvan"],
    "Şanlıurfa": ["Akçakale", "Birecik", "Bozova", "Ceylanpınar", "Eyyübiye", "Halfeti", "Haliliye", "Harran", "Hilvan",
                  "Karaköprü", "Siverek", "Suruç", "Viranşehir"],
    "Adana": ["Aladağ", "Ceyhan", "Çukurova", "Feke", "Karaisalı", "Karataş", "Kozan", "Pozantı", "Saimbeyli",
              "Sarıçam", "Seyhan", "Tufanbeyli", "Yumurtalık", "Yüreğir"],
    "Elazığ": ["Ağın", "Alacakaya", "Arıcak", "Baskil", "Karakoçan", "Keban", "Kovancılar", "Palu", "Sivrice"],
}
PROVINCE_ALIASES = {"Kahramanmaraş": ["maras", "k.maras", "kmaras"], "Gaziantep": ["antep"], "Şanlıurfa": ["urfa"]}
DISTRICT_ALIASES = {"Onikişubat": ["on iki subat", "12 subat"]}

_PLACES = {}   # indirgenmiş ad -> (il, ilçe veya None)
for _il, _ilceler in DISTRICTS.items():
    for _name in [_il] + PROVINCE_ALIASES.get(_il, []):
        _PLACES[fold(_name)] = (_il, None)
    for _ilce in _ilceler:
        for _name in [_ilce] + DISTRICT_ALIASES.get(_ilce, []):
            _PLACES[fold(_name)] = (_il, _ilce)
# Ek olarak yalnızca kesme işaretli ya da yaygın hal ekleri kabul edilir ("Hatay'da", "Antakyada"); "kilise" -> Kilis olmaz
_SUFFIX = r"(?:'\w*|da|de|ta|te|dan|den|tan|ten|daki|deki|taki|teki|li|lu|lilar|lular|nin|nun|in|un|ya|ye)?"
PLACE_RE = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(_PLACES, key=len, reverse=True)) + r")"
                      + _SUFFIX + r"\b")


def find_places(folded):
    """[(il, ilçe veya None), ...]; ilçesi bulunan il ayrıca tekrarlanmaz."""
    hits = [_PLACES[m.group(1)] for m in PLACE_RE.finditer(folded)]
    with_district = {il for il, ilce in hits if ilce}
    out = []
    for il, ilce in hits:
        if (ilce is None and il in with_district) or (il, ilce) in out:
            continue
        out.append((il, ilce))
    return out


# ----------------------------------------------------------------------------
# Adres ipucu, kişi sayısı, sinyal kelimeleri (indirgenmiş metinde)
# ----------------------------------------------------------------------------
# Adres parçasından önceki 1-2 kelime; başka bir adres kelimesi ya da maske olamaz ("mahallesi Trabzon caddesi" olmasın)
_MARKERS = (r"mahallesi|mahalle|mah|mh|sokak|sokagi|sok|sk|caddesi|cadde|cad|cd|bulvari|bulvar|blv|apartmani|apt|"
            r"sitesi|blok|blogu|no|user|mask|tel|url")
_W = rf"(?!(?:{_MARKERS})\b)[a-z0-9]+"
ADDRESS_RES = [
    re.compile(rf"\b(?:{_W}\s+){{1,2}}(?:mahallesi|mahalle|mah|mh)\b\.?"),
    re.compile(rf"\b(?:{_W}\s+){{1,2}}(?:sokak|sokagi|sok|sk|caddesi|cadde|cad|cd|bulvari|bulvar|blv)\b\.?"),
    re.compile(rf"\b(?:{_W}\s+){{1,2}}(?:apartmani|apt|sitesi|blok|blogu)\b\.?"),
    re.compile(r"\bno\s*[:.]?\s*\d+[a-z]?\b"),
    re.compile(r"\b\d+\s*\.?\s*kat\b|\bkat\s*[:.]?\s*\d+\b"),
]
_NUM = r"\d{1,4}|bir|iki|uc|dort|bes|alti|yedi|sekiz|dokuz|on|yirmi|otuz"
PEOPLE_RES = [re.compile(rf"\b(?:{_NUM})\s*(?:kisi|insan|cocuk|bebek|yarali|aile|hane|yasli|hasta|kadin|erkek|olu)\w*"),
              re.compile(r"\b\d{1,4}\s*(?:people|persons|children|kids|families|injured)\b")]
LIFE_RES = [re.compile(p) for p in [
    r"\bses(?:i|ler)?\s+(?:var|geliyor|geli\w*|duyul\w*|veriyor)", r"\benkaz\w*\s+alt\w*", r"\bgocuk\w*\s+alt\w*",
    r"\bcanli\s+(?:var|insan\w*|kisi\w*)", r"\byasiyor\w*", r"\bnefes\w*", r"\bsikis\w*", r"\bmahsur\w*",
    r"\bkurtarin\w*", r"\btermal\s+kamera\w*", r"\bkan\s+kayb\w*", r"\bagir\s+yarali\w*", r"\bbilinc\w*",
    r"\btrapped\b", r"\bunder\s+(?:the\s+)?rubble\b", r"\bburied\b"]]
VULNERABLE_RES = [re.compile(p) for p in [
    r"\bbebe(?:k|g)\w*", r"\bcocuk\w*", r"\bhamile\w*", r"\byasli\w*", r"\byatalak\w*", r"\bengelli\w*",
    r"\bdiyaliz\w*", r"\binsulin\w*", r"\boksijen\w*", r"\bbab(?:y|ies)\b", r"\bchild\w*", r"\bpregnant\b",
    r"\belderly\b", r"\bdisabled\b"]]
URGENT_RES = [re.compile(p) for p in [r"\bacil\w*", r"\bivedi\w*", r"\bimdat\b", r"\burgent\w*", r"\bemergency\b"]]

_TR_WORDS = {"ve", "bir", "var", "icin", "lazim", "yok", "acil", "cok", "bu", "da", "de", "ile", "yardim", "lutfen",
             "mahallesi", "gerek", "ihtiyac", "biz", "burada", "kisi", "su", "ses"}
_EN_WORDS = {"the", "and", "we", "need", "is", "are", "for", "please", "of", "to", "in", "help", "water", "food",
             "there", "our", "people", "no"}


def detect_language(text):
    words = re.findall(r"[a-z]+", fold(text))
    tr = sum(w in _TR_WORDS for w in words) + 2 * bool(re.search(r"[ğĞşŞıİçÇöÖüÜ]", text))
    en = sum(w in _EN_WORDS for w in words)
    return "Türkçe" if tr > en else "İngilizce" if en > tr else "Belirsiz"


def analyze_text(text):
    """Mesajdan kural tabanlı bilgiler. Özgün metin üzerinde çalışır (maskelemeden önce: telefon tespiti için)."""
    text = str(text)
    f = fold(text)
    return {
        "places": find_places(f),
        "address": _find(ADDRESS_RES, f, text),
        "people": _find(PEOPLE_RES, f, text),
        "life": _find(LIFE_RES, f, text),
        "vulnerable": _find(VULNERABLE_RES, f, text),
        "urgent": _find(URGENT_RES, f, text),
        "phone": bool(PHONE_RE.search(text) or LONG_DIGITS_RE.search(text)),
        "language": detect_language(text),
    }


def place_text(places):
    return ", ".join(f"{il} / {ilce}" if ilce else il for il, ilce in places)


# ----------------------------------------------------------------------------
# Öncelik ve yönlendirme
# ----------------------------------------------------------------------------
LEVELS = ["KRİTİK", "YÜKSEK", "NORMAL", "DÜŞÜK"]                 # sıralama için: küçük indeks = daha acil
BADGE = {"KRİTİK": "🔴 KRİTİK", "YÜKSEK": "🟠 YÜKSEK", "NORMAL": "🟡 NORMAL", "DÜŞÜK": "⚪ DÜŞÜK"}
LIFE_LABELS = ["arama_kurtarma", "saglik"]
ROUTES = {"arama_kurtarma": "Arama-kurtarma ekibi", "saglik": "Sağlık ekibi / ambulans",
          "barinma": "Barınma (çadır, battaniye, ısıtıcı)", "giysi": "Ayni yardım (giysi)", "gida": "Gıda dağıtımı",
          "su": "Su dağıtımı", "elektrik": "Enerji (jeneratör)", "ulasim": "Lojistik ve ulaşım"}


def priority(labels, positive, uncertain, info, relevant="ilgili"):
    """Öncelik seviyesi + gerekçeler. Eşiğe yakın (belirsiz) hayati etiketler de 'olası' sayılır: temkinli taraf."""
    idx = {l: j for j, l in enumerate(labels)}
    possible = [bool(positive[j] or uncertain[j]) for j in range(len(labels))]
    life_need = [l for l in LIFE_LABELS if l in idx and possible[idx[l]]]
    any_need = any(positive[j] for l, j in idx.items() if l != relevant)
    names = {"arama_kurtarma": "arama-kurtarma", "saglik": "sağlık"}

    if info["life"] and life_need:
        return "KRİTİK", [f"hayati sinyal ({', '.join(info['life'][:3])}) + model "
                          f"{' / '.join(names[l] for l in life_need)} ihtiyacı buldu"]
    if info["life"]:
        return "YÜKSEK", [f"hayati sinyal kelimeleri var ({', '.join(info['life'][:3])}) ama model "
                          "arama-kurtarma / sağlık bulmadı: kontrol edin"]
    if life_need:
        sure = all(positive[idx[l]] for l in life_need)
        return "YÜKSEK", [f"{' / '.join(names[l] for l in life_need)} ihtiyacı" + ("" if sure else " (eşiğe yakın)")]
    if any_need and (info["vulnerable"] or info["urgent"]):
        return "YÜKSEK", [f"ihtiyaç + {'hassas grup (' + ', '.join(info['vulnerable'][:3]) + ')' if info['vulnerable'] else 'acil ifadesi'}"]
    if any_need or positive[idx[relevant]] or uncertain[idx[relevant]]:
        return "NORMAL", ["yardım talebi, hayati sinyal yok"]
    return "DÜŞÜK", ["yardım talebi gibi görünmüyor"]


def routes(labels, positive, uncertain):
    out = []
    for j, l in enumerate(labels):
        if l in ROUTES and (positive[j] or uncertain[j]):
            out.append(ROUTES[l] + ("" if positive[j] and not uncertain[j] else " (kontrol sonrası)"))
    return out
