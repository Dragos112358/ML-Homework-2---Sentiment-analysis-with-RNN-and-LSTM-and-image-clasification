import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
from glob import glob
import zipfile
import pandas as pd
import random
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

# ==========================================
# 0. CONFIGURARE MEDIU & SPLIT
# ==========================================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Creăm folderele pentru output-urile cerute
os.makedirs("Poze/Tabele", exist_ok=True)
os.makedirs("Poze/Matrici", exist_ok=True)

# --- ⚠️ ALEGE AICI METODA DE SPLIT ⚠️ ---
# 'auto'   = Folosește folderele 'train'/'test' existente pe disc.
# 'random' = Unește tot ce găsește și împarte random 85% Train / 15% Val.
SPLIT_METHOD = 'random'


# SPLIT_METHOD = 'random'

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


set_seed(42)

# --- CONFIGURAȚII DATASET ---
# Alege datasetul activ
#DATASET_NAME = "land_patches"
DATASET_NAME = "imagebits"

FOLDER_NAME = "imagebits" if DATASET_NAME == "imagebits" else "land_patches"
ROOT_PATH = FOLDER_NAME
ZIP_NAME = f"{DATASET_NAME}.zip"

DEVICE = torch.device("cpu")  # Schimbă în 'cuda' dacă ai GPU
print(f"⚠️ Rulez pe: {DEVICE}")

# --- HIPERPARAMETRI ---
IMG_SIZE = 32
INPUT_DIM = IMG_SIZE * IMG_SIZE * 3
BATCH_SIZE = 64
EPOCHS = 80
LR_MAX = 3e-3
WEIGHT_DECAY = 1e-2

CLASSES_IMAGEBITS = ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
CLASSES_LAND = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
                'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
ACTIVE_CLASSES = CLASSES_IMAGEBITS if DATASET_NAME == "imagebits" else CLASSES_LAND
EXTENSIONS = ['*.jpg', '*.png', '*.jpeg', '*.tif']


# ==========================================
# 1. EXTRACTIE & DATASET
# ==========================================
def extract_dataset():
    # Dezarhivează doar dacă folderul nu există deja
    if not os.path.exists(FOLDER_NAME):
        if os.path.exists(ZIP_NAME):
            print("📦 Dezarhivez dataset-ul...")
            with zipfile.ZipFile(ZIP_NAME, 'r') as zip_ref:
                zip_ref.extractall(FOLDER_NAME)
    return True


class StrongDataset(Dataset):
    def __init__(self, data, labels, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        label = self.labels[idx]

        if self.transform:
            augmented = self.transform(image=img)
            img = augmented['image']

        flat_img = img.reshape(-1)
        return flat_img, torch.tensor(label, dtype=torch.long)


def get_transforms(augment=False):
    if augment:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), rotate=(-30, 30), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.CoarseDropout(
                num_holes_range=(1, 8), hole_height_range=(1, 4), hole_width_range=(1, 4), p=0.3
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])


# ==========================================
# 2. MODEL
# ==========================================
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.ln1(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x + residual


class PowerMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        hidden_dim = 512
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(0.2)
        )
        self.blocks = nn.Sequential(
            ResidualBlock(hidden_dim, dropout=0.2),
            ResidualBlock(hidden_dim, dropout=0.2),
            ResidualBlock(hidden_dim, dropout=0.2),
            ResidualBlock(hidden_dim, dropout=0.2)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        x = self.embedding(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


# ==========================================
# 3. ENGINE
# ==========================================
def train_experiment(name, augment, train_loader, val_loader, num_classes):
    print(f"\n🚀 Start {name} (Augment: {augment})")
    model = PowerMLP(INPUT_DIM, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR_MAX, steps_per_epoch=len(train_loader), epochs=EPOCHS, pct_start=0.3
    )

    history = []
    for epoch in range(EPOCHS):
        model.train()
        train_loss_acc = 0;
        correct = 0;
        total = 0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss_acc += loss.item() * X.size(0)
            _, pred = out.max(1)
            correct += pred.eq(y).sum().item();
            total += y.size(0)

        train_acc = correct / total
        train_loss = train_loss_acc / total

        model.eval()
        val_loss_acc = 0;
        val_correct = 0;
        val_total = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                loss = criterion(out, y)
                val_loss_acc += loss.item() * X.size(0)
                _, pred = out.max(1)
                val_correct += pred.eq(y).sum().item();
                val_total += y.size(0)

        val_acc = val_correct / val_total
        val_loss = val_loss_acc / val_total

        if (epoch + 1) % 5 == 0:
            print(f"Ep {epoch + 1:03d} | Train: {train_acc:.1%} | Val: \033[1;32m{val_acc:.1%}\033[0m")
        history.append({'Epoch': epoch + 1, 'Train_Acc': train_acc, 'Val_Acc': val_acc,
                        'Train_Loss': train_loss, 'Val_Loss': val_loss})

    return pd.DataFrame(history), model


# ==========================================
# 4. EVALUARE & SALVARE
# ==========================================
def evaluate_final_model(model, val_loader, model_name, classes):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            outputs = model(X)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix - {model_name}\nAcc: {acc:.2%} | F1: {f1:.4f}')
    plt.ylabel('Real')
    plt.xlabel('Predicție')
    plt.tight_layout()
    plt.savefig(f"Poze/Matrici/CM_{model_name}.png")
    plt.close()

    print(f"   📊 [{model_name}] Matrice salvată. Acc: {acc:.2%}, F1: {f1:.4f}")
    return acc, f1


# ==========================================
# 5. HELPER LOADERS
# ==========================================
def find_deep_folders(root_path):
    train_dir = None
    test_dir = None
    for root, dirs, files in os.walk(root_path):
        for d in dirs:
            folder_lower = d.lower()
            if folder_lower == 'train':
                train_dir = os.path.join(root, d)
            elif folder_lower in ['test', 'validation']:
                test_dir = os.path.join(root, d)
    return train_dir, test_dir


def load_images_from_path(base_path, active_classes):
    data = []
    labels = []
    print(f"   🔍 Scanez folderul: {base_path}")

    try:
        available_folders = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
        available_folders.sort()
    except:
        return np.array([]), np.array([])

    for idx, cls in enumerate(active_classes):
        target_path = None
        # Prioritate nume
        for f in available_folders:
            if f.lower() == cls.lower():
                target_path = os.path.join(base_path, f)
                break
        # Fallback index
        if not target_path:
            cand = str(idx + 1)
            if cand in available_folders:
                target_path = os.path.join(base_path, cand)
            elif str(idx) in available_folders:
                target_path = os.path.join(base_path, str(idx))

        if target_path:
            files = []
            for ext in EXTENSIONS:
                found = glob(os.path.join(target_path, "**", ext), recursive=True)
                if not found: found = glob(os.path.join(target_path, ext))
                files.extend(found)
            files = list(set(files))
            if len(files) > 0:
                # print(f"   ✅ Clasa '{cls}' -> '{os.path.basename(target_path)}' ({len(files)} img)")
                for f in files:
                    img = cv2.imread(f)
                    if img is None: continue
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    data.append(img)
                    labels.append(idx)

    return np.array(data), np.array(labels)


# ==========================================
# 6. MAIN
# ==========================================
if __name__ == "__main__":
    if extract_dataset():
        X_train, y_train = [], []
        X_val, y_val = [], []

        print(f"🔄 Metoda de împărțire selectată: {SPLIT_METHOD.upper()}")

        # LOGICA PENTRU MODUL 'AUTO' (TRAIN/TEST separat)
        if SPLIT_METHOD == 'auto':
            print("🕵️ Mod AUTO: Caut folderele 'train' și 'test'...")
            train_path, test_path = find_deep_folders(ROOT_PATH)

            if train_path and test_path:
                print(f"   ✅ Găsit Train: {train_path}")
                print(f"   ✅ Găsit Test:  {test_path}")

                # Incarcare date specifice (LandPatches are uneori foldere inversate ca logica)
                if DATASET_NAME == "land_patches":
                    print("   ℹ️ Dataset LandPatches detectat: Incarc 'test' ca TRAIN si 'train' ca VALIDATION.")
                    X_train, y_train = load_images_from_path(test_path, ACTIVE_CLASSES)
                    X_val, y_val = load_images_from_path(train_path, ACTIVE_CLASSES)
                else:
                    X_train, y_train = load_images_from_path(train_path, ACTIVE_CLASSES)
                    X_val, y_val = load_images_from_path(test_path, ACTIVE_CLASSES)

                # Shuffle doar la train
                if len(X_train) > 0:
                    idx = np.random.permutation(len(X_train))
                    X_train, y_train = X_train[idx], y_train[idx]
            else:
                print("⚠️ EROARE: Nu am găsit folderele 'train'/'test'.")
                print("   Voi încerca metoda RANDOM ca fallback.")
                SPLIT_METHOD = 'random'

        # LOGICA PENTRU MODUL 'RANDOM' (85/15)
        if SPLIT_METHOD == 'random':
            print("🎲 Mod RANDOM: Încarc toate imaginile și împart 85% Train / 15% Test...")
            # Incercam sa incarcam din radacina sau din train/test daca exista dar vrem sa le unim
            all_data, all_labels = load_images_from_path(ROOT_PATH, ACTIVE_CLASSES)

            # Daca functia de mai sus nu a gasit nimic in root, cautam in subfoldere
            if len(all_data) == 0:
                print("   ⚠️ Nu am găsit imagini în root. Caut recursiv în subfoldere 'train'/'test' pentru a le uni.")
                t_path, v_path = find_deep_folders(ROOT_PATH)
                if t_path:
                    d1, l1 = load_images_from_path(t_path, ACTIVE_CLASSES)
                    d2, l2 = load_images_from_path(v_path, ACTIVE_CLASSES) if v_path else ([], [])
                    if len(d1) > 0:
                        all_data = np.concatenate([d1, d2]) if len(d2) > 0 else d1
                        all_labels = np.concatenate([l1, l2]) if len(l2) > 0 else l1

            if len(all_data) == 0:
                print("❌ Nu am găsit deloc date! Verifică folderul și dezarhivarea.")
                exit()

            # Split Random 85/15
            indices = np.arange(len(all_data))
            np.random.shuffle(indices)  # Foloseste seed-ul 42 setat la inceput
            split = int(0.85 * len(all_data))

            train_idx, val_idx = indices[:split], indices[split:]
            X_train, y_train = all_data[train_idx], all_labels[train_idx]
            X_val, y_val = all_data[val_idx], all_labels[val_idx]

        print(f"\n📊 Statistici Finale Date: Train={len(X_train)}, Val={len(X_val)}")
        if len(X_train) == 0: exit()

        # LISTA PENTRU TABELUL FINAL
        summary_metrics = []

        # --- 1. Fara Augmentare ---
        ds_noaug = StrongDataset(X_train, y_train, get_transforms(False))
        ds_val = StrongDataset(X_val, y_val, get_transforms(False))
        dl_noaug = DataLoader(ds_noaug, batch_size=BATCH_SIZE, shuffle=True)
        dl_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False)

        df_no, model_no = train_experiment("MLP_NoAug", False, dl_noaug, dl_val, len(ACTIVE_CLASSES))
        df_no.to_csv("rezultate_mlp_fara_augmentari.csv", index=False)

        # Evaluare Finala
        acc_no, f1_no = evaluate_final_model(model_no, dl_val, "MLP_Fara_Augmentare", ACTIVE_CLASSES)
        summary_metrics.append({"Configuratie": "MLP Fara Augmentare", "Acuratete": acc_no, "F1-Score": f1_no})

        # --- 2. Cu Augmentare ---
        ds_aug = StrongDataset(X_train, y_train, get_transforms(True))
        dl_aug = DataLoader(ds_aug, batch_size=BATCH_SIZE, shuffle=True)

        df_yes, model_yes = train_experiment("MLP_Augmented", True, dl_aug, dl_val, len(ACTIVE_CLASSES))
        df_yes.to_csv("rezultate_mlp_cu_augmentari.csv", index=False)

        # Evaluare Finala
        acc_yes, f1_yes = evaluate_final_model(model_yes, dl_val, "MLP_Cu_Augmentare", ACTIVE_CLASSES)
        summary_metrics.append({"Configuratie": "MLP Cu Augmentare", "Acuratete": acc_yes, "F1-Score": f1_yes})

        # --- GENERARE TABEL FINAL ---
        df_summary = pd.DataFrame(summary_metrics)
        print("\n🏆 === TABEL DE PERFORMANȚĂ ===")
        print(df_summary)
        df_summary.to_csv("Poze/Tabele/Tabel_Sinteza.csv", index=False)
        print("💾 Tabel salvat în: Poze/Tabele/Tabel_Sinteza.csv")

        # Plot Evoluție
        plt.figure(figsize=(15, 6))
        plt.subplot(1, 2, 1)
        plt.plot(df_no['Epoch'], df_no['Val_Acc'], 'r--', label='Fara Aug')
        plt.plot(df_yes['Epoch'], df_yes['Val_Acc'], 'g-', linewidth=2, label='Cu Aug')
        plt.title('Comparatie Acuratețe')
        plt.legend();
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(df_no['Epoch'], df_no['Val_Loss'], 'r--', label='Fara Aug')
        plt.plot(df_yes['Epoch'], df_yes['Val_Loss'], 'g-', linewidth=2, label='Cu Aug')
        plt.title('Comparatie Loss')
        plt.legend();
        plt.grid(True, alpha=0.3)

        plt.savefig("rezultate_mlp_final.png")
        plt.show()
        print("\n✅ Gata!")