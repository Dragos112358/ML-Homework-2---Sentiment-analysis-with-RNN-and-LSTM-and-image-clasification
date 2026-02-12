# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns  # Adaugat pentru vizualizare matrice
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import requests
import gzip
import shutil
import random
import os
import warnings
from collections import Counter
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score

# ==========================================
# 0. CONFIGURARE MEDIU
# ==========================================
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"
warnings.filterwarnings('ignore')

SEED = 42


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


set_seed(SEED)
#DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DEVICE = torch.device('cpu')
print(f"🚀 Rulez pe: {DEVICE}")

# ==========================================
# 1. HIPERPARAMETRI
# ==========================================
EMBED_DIM = 300
HIDDEN_DIM = 64
NUM_LAYERS = 1
MAX_LEN = 200
BATCH_SIZE = 32
EPOCHS = 30
LR_RATE = 0.001
DROPOUT = 0.5
WEIGHT_DECAY = 1e-3


# ==========================================
# 2. PREPROCESARE SI DATASET
# ==========================================
def clean_text_ro(text):
    text = str(text).lower()
    text = text.replace("nu ", "nu_")
    text = text.replace("nici ", "nici_")
    text = text.replace("nicio ", "nicio_")
    text = re.sub(r'([!?])', r' \1 ', text)
    text = re.sub(r'[^a-z0-9ăâîșț_!?]', ' ', text)
    return text.split()


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len, augment=False):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
        self.augment = augment

    def __len__(self):
        return len(self.texts)

    def vectorizer(self, tokens):
        vec = [self.vocab.get(w, 1) for w in tokens][:self.max_len]
        if len(vec) < self.max_len:
            vec += [0] * (self.max_len - len(vec))
        return torch.tensor(vec, dtype=torch.long)

    def augment_text(self, tokens):
        if len(tokens) < 4: return tokens
        if random.random() < 0.3:
            idx = random.randint(0, len(tokens) - 1)
            tokens[idx] = '<UNK>'
        return tokens

    def __getitem__(self, idx):
        tokens = self.texts[idx]
        tokens_copy = tokens.copy()
        label = self.labels[idx]

        if self.augment:
            tokens_copy = self.augment_text(tokens_copy)

        x = self.vectorizer(tokens_copy)
        y = torch.tensor(label, dtype=torch.float)
        return x, y


# ==========================================
# 3. EMBEDDINGS
# ==========================================
def load_vectors(vocab):
    fname = 'cc.ro.300.vec'
    gz_fname = f'{fname}.gz'

    if not os.path.exists(fname) and not os.path.exists(gz_fname):
        print("⚠️ FastText lipsă. Folosesc Random.")
        return torch.nn.init.xavier_uniform_(torch.empty(len(vocab), EMBED_DIM))

    if os.path.exists(gz_fname) and not os.path.exists(fname):
        print("📦 Dezarhivez FastText...")
        with gzip.open(gz_fname, 'rb') as f_in:
            with open(fname, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)

    print("🧠 Incarc FastText...")
    embeddings = np.zeros((len(vocab), EMBED_DIM))
    scale = np.sqrt(3.0 / EMBED_DIM)
    embeddings[1:] = np.random.uniform(-scale, scale, (len(vocab) - 1, EMBED_DIM))

    count = 0
    if os.path.exists(fname):
        try:
            with open(fname, 'r', encoding='utf-8', newline='\n', errors='ignore') as f:
                f.readline()
                for line in f:
                    parts = line.rstrip().split(' ')
                    word = parts[0]
                    if word in vocab:
                        vec = np.array(parts[1:], dtype=np.float32)
                        if vec.shape[0] == EMBED_DIM:
                            embeddings[vocab[word]] = vec
                            count += 1
        except:
            pass
    print(f"✅ Mapate: {count}/{len(vocab)}")
    return torch.tensor(embeddings).float()


# ==========================================
# 4. MODEL
# ==========================================
class SentimentModel(nn.Module):
    def __init__(self, model_type, embedding_matrix):
        super().__init__()
        self.model_type = model_type
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=True, padding_idx=0)

        self.projection = nn.Sequential(
            nn.Linear(EMBED_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        if model_type == 'RNN':
            self.rnn = nn.RNN(HIDDEN_DIM, HIDDEN_DIM, num_layers=NUM_LAYERS,
                              bidirectional=True, batch_first=True)
        else:
            self.rnn = nn.LSTM(HIDDEN_DIM, HIDDEN_DIM, num_layers=NUM_LAYERS,
                               bidirectional=True, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(HIDDEN_DIM * 4, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        emb = self.embedding(x)
        emb = self.projection(emb)
        output, _ = self.rnn(emb)
        avg_pool = torch.mean(output, 1)
        max_pool, _ = torch.max(output, 1)
        concat = torch.cat((avg_pool, max_pool), 1)
        return self.fc(concat)


# ==========================================
# 5. HELPER PENTRU METRICI
# ==========================================
def calculate_metrics(y_true, y_pred):
    # Convertim în numpy array
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    return acc, precision, recall, f1


def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Negativ', 'Pozitiv'], yticklabels=['Negativ', 'Pozitiv'])
    plt.xlabel('Predicție')
    plt.ylabel('Real')
    plt.title(f'Matrice de Confuzie: {title}')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# ==========================================
# 6. ENGINE DE ANTRENARE (ACTUALIZAT)
# ==========================================
def train_engine(model_type, augment_status, train_dl, test_dl, emb_matrix, csv_filename):
    print(f"\n🔥 START: {model_type} | Augmentare: {augment_status}")
    set_seed(SEED)

    model = SentimentModel(model_type, emb_matrix).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.002,
                                                    steps_per_epoch=len(train_dl), epochs=EPOCHS)

    history_data = []

    # Variabile pentru a stoca ultimele predicții (pentru matricea de confuzie finală)
    final_targets = []
    final_preds = []

    for epoch in range(EPOCHS):
        # --- TRAIN ---
        model.train()
        train_loss_accum = 0
        train_preds_list = []
        train_targets_list = []

        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()

            out = model(x).squeeze()
            loss = criterion(out, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            preds = (torch.sigmoid(out) > 0.5).float()
            train_preds_list.extend(preds.detach().cpu().numpy())
            train_targets_list.extend(y.detach().cpu().numpy())
            train_loss_accum += loss.item()

        # Calcul metrici Train
        train_loss = train_loss_accum / len(train_dl)
        tr_acc, tr_prec, tr_rec, tr_f1 = calculate_metrics(train_targets_list, train_preds_list)

        # --- VALIDARE ---
        model.eval()
        val_loss_accum = 0
        val_preds_list = []
        val_targets_list = []

        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x).squeeze()
                loss = criterion(out, y)

                preds = (torch.sigmoid(out) > 0.5).float()
                val_preds_list.extend(preds.cpu().numpy())
                val_targets_list.extend(y.cpu().numpy())
                val_loss_accum += loss.item()

        # Calcul metrici Test
        val_loss = val_loss_accum / len(test_dl)
        val_acc, val_prec, val_rec, val_f1 = calculate_metrics(val_targets_list, val_preds_list)

        print(f"   Ep {epoch + 1:02d} | Train [L:{train_loss:.3f} Acc:{tr_acc:.3f} F1:{tr_f1:.3f}] | "
              f"Test [L:{val_loss:.3f} Acc:{val_acc:.3f} F1:{val_f1:.3f}]")

        # Salvăm datele complete
        history_data.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': tr_acc,
            'train_precision': tr_prec,
            'train_recall': tr_rec,
            'train_f1': tr_f1,
            'test_loss': val_loss,
            'test_acc': val_acc,
            'test_precision': val_prec,
            'test_recall': val_rec,
            'test_f1': val_f1,
            'model': model_type,
            'augment': augment_status
        })

        # Păstrăm ultimele rezultate pentru matricea de confuzie
        if epoch == EPOCHS - 1:
            final_targets = val_targets_list
            final_preds = val_preds_list

    # Salvare CSV detaliat
    df = pd.DataFrame(history_data)
    df.to_csv(csv_filename, index=False)
    print(f"💾 CSV salvat: {csv_filename}")

    # Generare și Salvare Matrice de Confuzie Finală
    cm_title = f"{model_type} (Aug: {augment_status})"
    cm_filename = f"CM_{model_type}_Aug_{augment_status}.png"
    plot_confusion_matrix(final_targets, final_preds, cm_title, cm_filename)
    print(f"🖼️ Matrice de confuzie salvată: {cm_filename}")

    return history_data


# ==========================================
# 7. MAIN
# ==========================================
if __name__ == "__main__":
    # 1. Încărcare date
    if not os.path.exists('train.csv'):
        print("⚠️ Creez date dummy (șterge dacă ai fișierele reale)...")
        data = ["film bun excelent", "film prost oribil"] * 500
        lbls = [1, 0] * 500
        df_train = pd.DataFrame({'text': data, 'label': lbls})
        df_test = pd.DataFrame({'text': data, 'label': lbls})
    else:
        df_train = pd.read_csv('train.csv')
        df_test = pd.read_csv('test.csv')

    if 'text' not in df_train.columns:
        df_train.rename(columns={df_train.columns[1]: 'text', df_train.columns[2]: 'label'}, inplace=True)
        df_test.rename(columns={df_test.columns[1]: 'text', df_test.columns[2]: 'label'}, inplace=True)

    # 2. Tokenizare și Vocabular
    print(">>> Tokenizare...")
    train_tokens = [clean_text_ro(t) for t in df_train['text']]
    test_tokens = [clean_text_ro(t) for t in df_test['text']]

    word_counts = Counter([w for seq in train_tokens for w in seq])
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for w, c in word_counts.items():
        if c >= 2: vocab[w] = len(vocab)
    print(f"Vocabular: {len(vocab)}")

    emb_matrix = load_vectors(vocab)

    # 3. Pregătire Dataset-uri
    ds_train_simple = TextDataset(train_tokens, df_train['label'].values, vocab, MAX_LEN, augment=False)
    ds_train_aug = TextDataset(train_tokens, df_train['label'].values, vocab, MAX_LEN, augment=True)
    ds_test = TextDataset(test_tokens, df_test['label'].values, vocab, MAX_LEN, augment=False)

    dl_train_simple = DataLoader(ds_train_simple, batch_size=BATCH_SIZE, shuffle=True)
    dl_train_aug = DataLoader(ds_train_aug, batch_size=BATCH_SIZE, shuffle=True)
    dl_test = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False)

    # 4. Rulare Experimente
    experiments = [
        ("RNN", "NU", dl_train_simple, "rezultate_RNN_fara_augmentare.csv"),
        ("RNN", "DA", dl_train_aug, "rezultate_RNN_cu_augmentare.csv"),
        ("LSTM", "NU", dl_train_simple, "rezultate_LSTM_fara_augmentare.csv"),
        ("LSTM", "DA", dl_train_aug, "rezultate_LSTM_cu_augmentare.csv"),
    ]

    all_histories = []

    for model_name, aug_status, train_loader, csv_name in experiments:
        hist = train_engine(model_name, aug_status, train_loader, dl_test, emb_matrix, csv_name)
        all_histories.extend(hist)

    # 5. Plotare Comparativă (F1-Score)
    print("\n📊 Generare grafic comparativ F1-Score...")
    full_df = pd.DataFrame(all_histories)

    plt.figure(figsize=(12, 6))
    styles = {
        ('RNN', 'NU'): ('red', '--', 'RNN Fara Aug'),
        ('RNN', 'DA'): ('red', '-', 'RNN Cu Aug'),
        ('LSTM', 'NU'): ('blue', '--', 'LSTM Fara Aug'),
        ('LSTM', 'DA'): ('blue', '-', 'LSTM Cu Aug')
    }

    for (model, aug), group in full_df.groupby(['model', 'augment']):
        color, style, label = styles[(model, aug)]
        plt.plot(group['epoch'], group['test_f1'], color=color, linestyle=style, label=label, linewidth=2)

    plt.title("Comparație F1-Score Test: RNN vs LSTM")
    plt.xlabel("Epocă")
    plt.ylabel("F1-Score Test")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('grafic_comparativ_f1.png')
    plt.show()

    print("✅ Gata! Verifică fișierele PNG și CSV generate.")