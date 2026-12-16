"""
Hazır kelime vektörleri: GloVe Twitter (2 milyar tweet, 200 boyut; Pennington ve ark., 2014).

Kullanım:
    from src.embeddings import glove_matrix
    matrix, coverage = glove_matrix(vocab.itos, vocab.counts)   # (kelime sayısı, 200) numpy dizisi

Dosya (yaklaşık 795 MB) ilk kullanımda data/embeddings/ altına iner; GitHub'a yüklenmez.
Vektörler yalnızca Embedding katmanının başlangıç değeridir, eğitim sırasında güncellenmeye devam eder.
"""
import gzip
import re
import urllib.request

import numpy as np

from src.data import ROOT, SEED

GLOVE_URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
             "glove-twitter-200/glove-twitter-200.gz")
GLOVE_PATH = ROOT / "data" / "embeddings" / "glove-twitter-200.gz"
GLOVE_DIM = 200

# Bizim yazımımız -> GloVe'un özel belirteçleri
SPECIAL = {"@user": "<user>", "url": "<url>", "http": "<url>", "https": "<url>"}


def download_glove(path=GLOVE_PATH):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")   # yarım kalan indirme tam dosya sanılmasın
    print(f"  GloVe indiriliyor (795 MB): {path}")
    with urllib.request.urlopen(GLOVE_URL) as r, open(tmp, "wb") as f:
        expected = int(r.headers.get("Content-Length", 0))
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if expected and tmp.stat().st_size != expected:
        raise IOError("GloVe indirmesi yarım kaldı, hücreyi tekrar çalıştırın.")
    tmp.replace(path)
    return path


def glove_keys(word):
    """Kelimenin GloVe'da aranacağı yazımlar, sırayla. Her aday bir parça listesidir;
    birden çok parça varsa (don't -> do + n't) vektörlerin ortalaması alınır."""
    if word in SPECIAL:
        return [[SPECIAL[word]]]
    keys = [[word]]
    if word.isdigit():
        keys.append(["<number>"])
    if word.endswith("n't") and len(word) > 3:
        keys.append([word[:-3], "n't"])
    elif "'" in word:
        base, suffix = re.fullmatch(r"(.*?)('.*)", word).groups()
        keys.append([base, suffix])
        keys.append([base])
    return keys


def glove_matrix(itos, counts=None, path=None):
    """itos: kelime listesi (ilk ikisi <pad>, <unk>). counts: kelime -> train'deki sayısı (kapsama için).
    Dönüş: (matris, kapsama sözlüğü). GloVe'da olmayan kelimeler, bulunanlarla aynı ölçekte rastgele başlar."""
    path = download_glove() if path is None else path
    words = itos[2:]
    wanted = {part for w in words for key in glove_keys(w) for part in key}

    vectors = {}
    with gzip.open(path, "rb") as f:
        f.readline()                                        # başlık: kelime sayısı ve boyut
        for line in f:
            token, rest = line.split(b" ", 1)
            token = token.decode("utf-8", errors="ignore")
            if token in wanted and token not in vectors:
                vec = np.array(rest.split(), dtype=np.float32)
                if len(vec) == GLOVE_DIM:
                    vectors[token] = vec

    if not vectors:
        raise ValueError(f"GloVe dosyasında hiçbir kelime bulunamadı: {path}")
    all_found = np.stack(list(vectors.values()))
    rng = np.random.RandomState(SEED)
    matrix = rng.normal(all_found.mean(), all_found.std(), (len(itos), GLOVE_DIM)).astype(np.float32)
    matrix[0] = 0.0                                         # <pad>

    found = []
    for i, w in enumerate(words, start=2):
        for key in glove_keys(w):
            if all(part in vectors for part in key):
                matrix[i] = np.mean([vectors[part] for part in key], axis=0)
                found.append(w)
                break

    coverage = {"vocab": len(found) / max(len(words), 1)}
    if counts:
        coverage["tokens"] = sum(counts[w] for w in found) / max(sum(counts[w] for w in words), 1)
    return matrix, coverage
