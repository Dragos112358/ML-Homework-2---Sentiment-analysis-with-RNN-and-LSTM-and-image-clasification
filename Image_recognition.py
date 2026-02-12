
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
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
import random
# IMPORT ESENȚIAL PENTRU HOG
from skimage.feature import hog

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ==========================================
# 0. FOLDERE PENTRU SALVARE
# ==========================================
os.makedirs("Poze/Tabele", exist_ok=True)
os.makedirs("Poze/Matrici", exist_ok=True)

# ==========================================
# 1. CONFIGURAȚII & SEED
# ==========================================
# SCHIMBĂ AICI DATASETUL DORIT: "land_patches" SAU "imagebits"
DATASET_NAME = "land_patches"

# === CONFIGURARE SPLIT (NOU) ===
# "random" = Unește tot ce găsește și împarte aleatoriu 85/15 (Seed 42)
# "auto"   = Folosește folderele 'train' și 'test' exact cum sunt pe disk
SPLIT_MODE = "random"
SEED_VAL = 42

FOLDER_NAME = "land_patches" if DATASET_NAME == "land_patches" else "imagebits"
ZIP_NAME = f"{DATASET_NAME}.zip"

# Device - Setat pe CPU conform cerinței
DEVICE = torch.device('cpu')
print(f"⚠️ Rulez pe: {DEVICE}")

IMG_SIZE = 64
HOG_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 30
LR = 0.001

CLASSES_IMAGEBITS = ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
CLASSES_LAND = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
                'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

ACTIVE_CLASSES = CLASSES_IMAGEBITS if DATASET_NAME == "imagebits" else CLASSES_LAND
EXTENSIONS = ['*.jpg', '*.png', '*.jpeg', '*.tif']
ROOT_PATH = FOLDER_NAME


# Funcție pentru reproductibilitate (Seed)
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"🌱 Seed setat la: {seed}")


# ==========================================
# 2. DATASET & TRANSFORMS
# ==========================================
def extract_dataset():
    # Funcția rămâne, dar nu va face nimic dacă folderul există deja
    if not os.path.exists(FOLDER_NAME):
        if os.path.exists(ZIP_NAME):
            print(f"📦 Dezarhivez {ZIP_NAME}...")
            with zipfile.ZipFile(ZIP_NAME, 'r') as zip_ref:
                zip_ref.extractall(FOLDER_NAME)
    return True


# --- MIXUP ---
def mixup_data(x, y, alpha=0.4):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    index = torch.randperm(x.size(0)).to(DEVICE)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# --- DATASETS ---
class HOG_MLP_Dataset(Dataset):
    def __init__(self, data, labels, augment=False):
        self.data = data
        self.labels = labels
        self.augment = augment
        self.aug = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=10, p=0.5)
        ])

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        label = self.labels[idx]
        if self.augment:
            img = self.aug(image=img)['image']
        fd = hog(img, orientations=9, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), channel_axis=-1, feature_vector=True)
        return torch.tensor(fd, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


class CNN_Dataset(Dataset):
    def __init__(self, data, labels, transform):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        return self.transform(image=self.data[idx])['image'], self.labels[idx]


# --- TRANSFORMS CNN ---
def get_aug_transforms(split='train'):
    if split == 'val':
        return A.Compose([A.Normalize(), ToTensorV2()])
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(0.1, 0.1), rotate=(-15, 15), p=0.5),
        A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(4, 8), hole_width_range=(4, 8), p=0.3),
        A.Normalize(),
        ToTensorV2()
    ])


def get_clean_transforms(split='train'):
    return A.Compose([A.Normalize(), ToTensorV2()])


# ==========================================
# 3. ARHITECTURI
# ==========================================
class HOG_MLP(nn.Module):
    def __init__(self, num_classes, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x): return self.net(x)


class ResNet9(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()

        def conv_block(in_c, out_c, pool=False):
            layers = [nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                      nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)]
            if pool: layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.conv1 = conv_block(in_channels, 64)
        self.conv2 = conv_block(64, 128, pool=True)
        self.res1 = nn.Sequential(conv_block(128, 128), conv_block(128, 128))
        self.conv3 = conv_block(128, 256, pool=True)
        self.conv4 = conv_block(256, 512, pool=True)
        self.res2 = nn.Sequential(conv_block(512, 512), conv_block(512, 512))
        self.classifier = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                                        nn.Linear(512, num_classes))

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        return self.classifier(out)


# ==========================================
# 4. ENGINE DE ANTRENARE & EVALUARE
# ==========================================
def evaluate_and_save(model, val_dl, model_name, class_names):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in val_dl:
            X, y = X.to(DEVICE), y.to(DEVICE)
            outputs = model(X)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Matrice de Confuzie - {model_name}\nAcc: {acc:.2%} | F1: {f1:.4f}')
    plt.ylabel('Real')
    plt.xlabel('Prezis')
    plt.tight_layout()

    save_path = f"Poze/Matrici/Confusion_Matrix_{model_name}.png"
    plt.savefig(save_path)
    plt.close()

    print(f"   📊 [{model_name}] Matrice salvată în {save_path}")
    return acc, f1


def train_model(model, train_dl, val_dl, name="Model", use_mixup=False):
    print(f"\n🚀 Start Antrenare: {name} (Mixup: {use_mixup})")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, steps_per_epoch=len(train_dl), epochs=EPOCHS)

    history_data = []
    best_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        train_loss_sum, correct, total, samples_count = 0, 0, 0, 0
        for X, y in train_dl:
            X, y = X.to(DEVICE), y.to(DEVICE)
            bs = X.size(0)
            samples_count += bs
            optimizer.zero_grad()
            if use_mixup and np.random.random() < 0.5:
                inputs, targets_a, targets_b, lam = mixup_data(X, y, alpha=0.4)
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
                outputs = model(X)
                loss = criterion(outputs, y)
                _, pred = outputs.max(1)
                correct += pred.eq(y).sum().item()
                total += bs
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss_sum += loss.item() * bs

        avg_train_loss = train_loss_sum / samples_count
        epoch_train_acc = correct / total if total > 0 else 0.0

        model.eval()
        val_loss_sum, val_corr, val_tot = 0, 0, 0
        with torch.no_grad():
            for X, y in val_dl:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                val_loss_sum += criterion(out, y).item() * X.size(0)
                _, pred = out.max(1)
                val_corr += pred.eq(y).sum().item()
                val_tot += y.size(0)

        avg_val_loss = val_loss_sum / val_tot
        epoch_val_acc = val_corr / val_tot

        history_data.append({'Model': name, 'Epoch': epoch + 1, 'Train_Loss': avg_train_loss,
                             'Train_Acc': epoch_train_acc, 'Val_Loss': avg_val_loss, 'Val_Acc': epoch_val_acc})
        if epoch_val_acc > best_acc: best_acc = epoch_val_acc

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"[{name}] Ep {epoch + 1} | V.Acc: \033[1;32m{epoch_val_acc:.1%}\033[0m")

    return pd.DataFrame(history_data), best_acc


# ==========================================
# 5. DATA LOADING HELPER
# ==========================================
def load_data_from_folder(base_path, active_classes):
    data = []
    labels = []
    print(f"🔍 Încep scanarea în: {base_path}")

    try:
        available_folders = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
        available_folders.sort()
    except Exception as e:
        # Nu printăm eroare critică dacă folderul nu există (e.g. poate nu avem folder 'test')
        return np.array([]), np.array([])

    for label_idx, class_name in enumerate(active_classes):
        found_path = None
        # 1. Căutare după Nume
        for folder in available_folders:
            if folder.lower() == class_name.lower():
                found_path = os.path.join(base_path, folder)
                break
        # 2. Căutare după Index (specific ImageBits 1..10)
        if not found_path:
            candidate_num = str(label_idx + 1)
            if candidate_num in available_folders:
                found_path = os.path.join(base_path, candidate_num)
            elif str(label_idx) in available_folders:
                pass

        if found_path:
            files = []
            for ext in EXTENSIONS:
                files.extend(glob(os.path.join(found_path, "**", ext), recursive=True))
                if not files:
                    files.extend(glob(os.path.join(found_path, ext)))
            files = list(set(files))
            if len(files) > 0:
                for f in files:
                    img = cv2.imread(f)
                    if img is None: continue
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    data.append(img)
                    labels.append(label_idx)

    if len(data) > 0:
        return np.array(data), np.array(labels)
    else:
        return np.array([]), np.array([])


# ==========================================
# 6. MAIN
# ==========================================
if __name__ == "__main__":
    # 1. Setăm Seed-ul pentru reproductibilitate
    set_seed(SEED_VAL)

    if extract_dataset():
        print("📥 Pregătire date...")

        # Identificăm căile posibile (Train/Test)
        train_path = None
        test_path = None

        possible_train = glob(os.path.join(ROOT_PATH, "**", "train"), recursive=True) + glob(
            os.path.join(ROOT_PATH, "**", "TRAIN"), recursive=True)
        if possible_train: train_path = possible_train[0]

        possible_test = glob(os.path.join(ROOT_PATH, "**", "test"), recursive=True) + glob(
            os.path.join(ROOT_PATH, "**", "TEST"), recursive=True)
        if possible_test: test_path = possible_test[0]

        # Initializare variabile date
        train_data, train_labels = np.array([]), np.array([])
        val_data, val_labels = np.array([]), np.array([])

        print(f"🔧 SPLIT_MODE SELECTAT: {SPLIT_MODE}")

        # --- LOGICA A: RANDOM SPLIT (Merge + 85/15) ---
        if SPLIT_MODE == "random":
            all_data = []
            all_labels = []

            # 1. Încarcăm datele din TRAIN (dacă există)
            if train_path:
                print(f"   -> Încarc date din folderul TRAIN găsit: {train_path}")
                d1, l1 = load_data_from_folder(train_path, ACTIVE_CLASSES)
                if len(d1) > 0:
                    all_data.append(d1)
                    all_labels.append(l1)

            # 2. Încarcăm datele din TEST (dacă există)
            if test_path:
                print(f"   -> Încarc date din folderul TEST găsit: {test_path}")
                d2, l2 = load_data_from_folder(test_path, ACTIVE_CLASSES)
                if len(d2) > 0:
                    all_data.append(d2)
                    all_labels.append(l2)

            # 3. Dacă nu am găsit structura train/test deloc, scanăm rădăcina
            if not train_path and not test_path:
                print(f"   -> Nu am găsit foldere train/test. Scanez rădăcina: {ROOT_PATH}")
                d3, l3 = load_data_from_folder(ROOT_PATH, ACTIVE_CLASSES)
                if len(d3) > 0:
                    all_data.append(d3)
                    all_labels.append(l3)

            # Concatenare finală și Împărțire
            if len(all_data) > 0:
                final_data = np.concatenate(all_data)
                final_labels = np.concatenate(all_labels)
                print(f"   ✅ Total imagini găsite și unite: {len(final_data)}")

                # SHUFFLE cu SEED
                indices = np.arange(len(final_data))
                np.random.shuffle(indices)  # Folosește seed-ul 42

                # Split 85% / 15%
                split_idx = int(0.85 * len(final_data))
                train_idx, val_idx = indices[:split_idx], indices[split_idx:]

                train_data, train_labels = final_data[train_idx], final_labels[train_idx]
                val_data, val_labels = final_data[val_idx], final_labels[val_idx]
            else:
                print("❌ EROARE CRITICĂ: Nu s-au găsit imagini nicăieri!")
                exit()

        # --- LOGICA B: AUTO (Păstrează structura folderelor) ---
        elif SPLIT_MODE == "auto":
            if train_path and test_path:
                print("   -> Folosesc separarea existentă (Train/Test) de pe disk.")
                if DATASET_NAME == "land_patches":
                    # Unele dataseturi land_patches au train/test inversate în nume sau logică,
                    # ajustăm conform cerințelor anterioare
                    train_data, train_labels = load_data_from_folder(test_path, ACTIVE_CLASSES)
                    val_data, val_labels = load_data_from_folder(train_path, ACTIVE_CLASSES)
                else:
                    train_data, train_labels = load_data_from_folder(train_path, ACTIVE_CLASSES)
                    val_data, val_labels = load_data_from_folder(test_path, ACTIVE_CLASSES)
            else:
                print("❌ Mod 'auto' selectat, dar nu am găsit folderele train/test separate.")
                exit()

        print(f"📊 Statistici Finale: Train={len(train_data)} (85%), Val={len(val_data)} (15%)")
        if len(train_data) == 0: exit()

        # LISTA PENTRU TABELUL FINAL
        final_metrics = []

        # HOG Dim - Calculăm o singură dată dimensiunea vectorului HOG
        dummy_ds = HOG_MLP_Dataset(train_data[:1], train_labels[:1], augment=False)
        dummy_x, _ = dummy_ds[0]
        hog_dim = dummy_x.shape[0]

        # ============================================================
        # 1. MLP - FĂRĂ AUGMENTĂRI
        # ============================================================
        print("\n=== [1/4] MLP Fara Augmentari ===")
        ds_mlp_no = HOG_MLP_Dataset(train_data, train_labels, augment=False)
        ds_val_mlp = HOG_MLP_Dataset(val_data, val_labels, augment=False)
        dl_train = DataLoader(ds_mlp_no, batch_size=BATCH_SIZE, shuffle=True)
        dl_val = DataLoader(ds_val_mlp, batch_size=BATCH_SIZE)

        model = HOG_MLP(len(ACTIVE_CLASSES), hog_dim).to(DEVICE)
        df_mlp_no, _ = train_model(model, dl_train, dl_val, "MLP_NoAug", use_mixup=False)
        df_mlp_no.to_csv("rezultate_mlp_fara_augmentari.csv", index=False)

        # Evaluare si Salvare Matrice
        acc, f1 = evaluate_and_save(model, dl_val, "MLP_Fara_Augmentare", ACTIVE_CLASSES)
        final_metrics.append({"Model": "MLP", "Augmentare": "NU", "Acuratete": acc, "F1-Score": f1})

        # ============================================================
        # 2. MLP - CU AUGMENTĂRI
        # ============================================================
        print("\n=== [2/4] MLP Augmented ===")
        ds_mlp_aug = HOG_MLP_Dataset(train_data, train_labels, augment=True)
        dl_train = DataLoader(ds_mlp_aug, batch_size=BATCH_SIZE, shuffle=True)

        model = HOG_MLP(len(ACTIVE_CLASSES), hog_dim).to(DEVICE)
        df_mlp_aug, _ = train_model(model, dl_train, dl_val, "MLP_Augmented", use_mixup=False)
        df_mlp_aug.to_csv("rezultate_mlp_cu_augmentari.csv", index=False)

        acc, f1 = evaluate_and_save(model, dl_val, "MLP_Cu_Augmentare", ACTIVE_CLASSES)
        final_metrics.append({"Model": "MLP", "Augmentare": "DA", "Acuratete": acc, "F1-Score": f1})

        # ============================================================
        # 3. CNN - FĂRĂ AUGMENTĂRI
        # ============================================================
        print("\n=== [3/4] CNN Fara Augmentari ===")
        ds_cnn_no = CNN_Dataset(train_data, train_labels, get_clean_transforms('train'))
        ds_val_cnn = CNN_Dataset(val_data, val_labels, get_clean_transforms('val'))
        dl_train = DataLoader(ds_cnn_no, batch_size=BATCH_SIZE, shuffle=True)
        dl_val = DataLoader(ds_val_cnn, batch_size=BATCH_SIZE)

        model = ResNet9(3, len(ACTIVE_CLASSES)).to(DEVICE)
        df_cnn_no, _ = train_model(model, dl_train, dl_val, "CNN_NoAug", use_mixup=False)
        df_cnn_no.to_csv("rezultate_cnn_fara_augmentari.csv", index=False)

        acc, f1 = evaluate_and_save(model, dl_val, "CNN_Fara_Augmentare", ACTIVE_CLASSES)
        final_metrics.append({"Model": "CNN", "Augmentare": "NU", "Acuratete": acc, "F1-Score": f1})

        # ============================================================
        # 4. CNN - CU AUGMENTĂRI
        # ============================================================
        print("\n=== [4/4] CNN Augmented ===")
        ds_cnn_aug = CNN_Dataset(train_data, train_labels, get_aug_transforms('train'))
        dl_train = DataLoader(ds_cnn_aug, batch_size=BATCH_SIZE, shuffle=True)

        model = ResNet9(3, len(ACTIVE_CLASSES)).to(DEVICE)
        df_cnn_aug, _ = train_model(model, dl_train, dl_val, "CNN_Augmented", use_mixup=True)
        df_cnn_aug.to_csv("rezultate_cnn_cu_augmentari.csv", index=False)

        acc, f1 = evaluate_and_save(model, dl_val, "CNN_Cu_Augmentare", ACTIVE_CLASSES)
        final_metrics.append({"Model": "CNN", "Augmentare": "DA", "Acuratete": acc, "F1-Score": f1})

        # ============================================================
        # 5. GENERARE TABEL FINAL
        # ============================================================
        df_metrics = pd.DataFrame(final_metrics)
        print("\n📊 === TABEL FINAL DE PERFORMANȚĂ ===")
        print(df_metrics)

        # Salvare CSV
        df_metrics.to_csv("Poze/Tabele/Tabel_Performanta.csv", index=False)
        print("💾 Tabel salvat în Poze/Tabele/Tabel_Performanta.csv")

        # ============================================================
        # GRAFICE
        # ============================================================
        print("\n📊 Generare grafice...")
        plt.figure(figsize=(14, 6))

        plt.subplot(1, 2, 1)
        plt.plot(df_mlp_no['Epoch'], df_mlp_no['Val_Acc'], label='MLP No Aug', linestyle='--', color='blue')
        plt.plot(df_mlp_aug['Epoch'], df_mlp_aug['Val_Acc'], label='MLP Aug', color='cyan')
        plt.title('MLP Comparatie')
        plt.xlabel('Epoca')
        plt.ylabel('Acc')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(df_cnn_no['Epoch'], df_cnn_no['Val_Acc'], label='CNN No Aug', linestyle='--', color='red')
        plt.plot(df_cnn_aug['Epoch'], df_cnn_aug['Val_Acc'], label='CNN Aug', color='orange')
        plt.title('CNN Comparatie')
        plt.xlabel('Epoca')
        plt.ylabel('Acc')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig("comparatie_completa_4_modele.png")
        plt.show()

        print("\n✅ Gata! Toate cerințele sunt îndeplinite.")