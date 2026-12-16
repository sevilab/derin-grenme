"""
PyTorch ile sıfırdan eğitilen modellerin (TextCNN, BiLSTM, CNN-BiLSTM) ortak kodu:
kelime dağarcığı, metni sayılara çevirme, eğitim döngüsü (erken durdurmalı) ve tahmin.

Test seti burada hiç kullanılmaz: en iyi epoch yalnızca val setine göre seçilir.
"""
import copy
import random
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score

PAD, UNK = 0, 1
MAX_LEN = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKEN_RE = re.compile(r"@user|\w+(?:'\w+)?|[!?]")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Metin -> sayı
# ----------------------------------------------------------------------------
def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class Vocab:
    """Yalnızca train metinlerinden kurulur (val/test kelimeleri sızmasın)."""

    def __init__(self, itos, counts=None):
        self.itos = list(itos)
        self.counts = counts            # kelime -> train'deki sayısı (GloVe kapsamasını ölçmek için)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, min_freq=2, max_size=30000):
        counts = Counter(t for text in texts for t in tokenize(text))
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        return cls(["<pad>", "<unk>"] + words, counts)

    def __len__(self):
        return len(self.itos)

    def encode(self, texts, max_len=MAX_LEN):
        X = np.full((len(texts), max_len), PAD, dtype=np.int64)
        for i, text in enumerate(texts):
            ids = [self.stoi.get(t, UNK) for t in tokenize(text)[:max_len]] or [UNK]
            X[i, :len(ids)] = ids
        return torch.from_numpy(X)


# ----------------------------------------------------------------------------
# Tahmin ve val skoru
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_logits(model, X, batch_size=512):
    model.eval()
    return torch.cat([model(X[i:i + batch_size].to(DEVICE)).cpu() for i in range(0, len(X), batch_size)])


def predict_proba(model, X, task):
    logits = predict_logits(model, X)
    return (torch.sigmoid(logits) if task == "multilabel" else torch.softmax(logits, dim=1)).numpy()


def val_score(y, probs, task):
    """Çok etiketli: makro ortalama kesinlik (eşikten bağımsız). Tek etiketli: makro-F1."""
    if task == "multilabel":
        cols = [j for j in range(y.shape[1]) if y[:, j].sum() > 0]
        return float(np.mean([average_precision_score(y[:, j], probs[:, j]) for j in cols]))
    return float(f1_score(y, probs.argmax(axis=1), average="macro", zero_division=0))


# ----------------------------------------------------------------------------
# Eğitim
# ----------------------------------------------------------------------------
def train_model(model, Xtr, ytr, Xva, yva, task, epochs=20, patience=3, lr=1e-3, batch_size=64, verbose=True):
    """Val skoru `patience` epoch boyunca iyileşmezse durur ve en iyi epoch'un ağırlıklarını geri yükler.
    Dönüş: (model, epoch geçmişi)"""
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss() if task == "multilabel" else nn.CrossEntropyLoss()

    def to_target(y):
        return torch.from_numpy(np.asarray(y)).to(torch.float32 if task == "multilabel" else torch.int64)

    X, Y = Xtr.to(DEVICE), to_target(ytr).to(DEVICE)
    Yva = to_target(yva)
    history, best_score, best_state, best_epoch = [], -1.0, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        perm = torch.randperm(len(X)).to(DEVICE)
        for i in range(0, len(X), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X[idx]), Y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * len(idx)

        logits = predict_logits(model, Xva)
        probs = (torch.sigmoid(logits) if task == "multilabel" else torch.softmax(logits, dim=1)).numpy()
        row = {"epoch": epoch, "train_loss": total / len(X), "val_loss": loss_fn(logits, Yva).item(),
               "val_score": val_score(yva, probs, task)}
        history.append(row)
        if verbose:
            print(f"    epoch {epoch:>2}  train_loss={row['train_loss']:.4f}  val_loss={row['val_loss']:.4f}"
                  f"  val_skor={row['val_score']:.4f}")

        if row["val_score"] > best_score:
            best_score, best_epoch = row["val_score"], epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    if verbose:
        print(f"    en iyi epoch: {best_epoch} (val_skor={best_score:.4f})")
    return model, history
