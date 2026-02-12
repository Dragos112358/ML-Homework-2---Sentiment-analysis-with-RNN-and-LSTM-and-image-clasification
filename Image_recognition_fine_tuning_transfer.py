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
import seaborn as sns
from glob import glob
import zipfile
from skimage.feature import hog
import pandas as pd
import copy
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ==========================================
# 1. CONFIGURAȚII
# ==========================================
TARGET_DATASET = "land_patches"
SOURCE_DATASET = "imagebits"

MODEL_SAVE_DIR = "Best_models"
CSV_SAVE_DIR = "Rezultate_CSV"
IMG_SAVE_DIR = "Rezultate_Imagini"  # Folder nou pentru matrici

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(CSV_SAVE_DIR, exist_ok=True)
os.makedirs(IMG_SAVE_DIR, exist_ok=True)

DEVICE = torch.device('cpu')  # Schimbă în 'cuda' dacă ai GPU
print(f"⚠️ Rulez pe: {DEVICE}")

# Hiperparametri
IMG_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 30
LR_SCRATCH = 1e-3
LR_FINETUNE = 1e-4

CLASSES_IMAGEBITS = ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
CLASSES_LAND = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
                'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
EXTENSIONS = ['*.jpg', '*.png', '*.jpeg', '*.tif']


# ==========================================
# 2. UTILS & METRICI (NOU)
# ==========================================
def extract_dataset(dataset_name):
    folder_name = "dataset_imagebits" if dataset_name == "imagebits" else "dataset_land_patches"
    zip_name = f"{dataset_name}.zip"
    if not os.path.exists(folder_name):
        if os.path.exists(zip_name):
            print(f"📦 Dezarhivez {dataset_name}...")
            with zipfile.ZipFile(zip_name, 'r') as zip_ref:
                zip_ref.extractall(folder_name)
        else:
            return None
    return folder_name


def calculate_metrics(y_true, y_pred):
    """Calculează Accuracy, Precision, Recall, F1 (Weighted)"""
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    return acc, prec, rec, f1


def plot_confusion_matrix(y_true, y_pred, classes, model_name):
    """Generează și salvează matricea de confuzie"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Real')
    plt.xlabel('Predicție')
    plt.tight_layout()
    save_path = os.path.join(IMG_SAVE_DIR, f"CM_{model_name}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"🖼️ Matrice de confuzie salvată: {save_path}")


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
        self.aug = A.Compose([A.HorizontalFlip(p=0.5), A.Rotate(limit=10, p=0.5)])

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        label = self.labels[idx]
        if self.augment: img = self.aug(image=img)['image']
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


# --- TRANSFORMS ---
def get_aug_transforms(split='train'):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(0.1, 0.1), rotate=(-15, 15), p=0.5),
        A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(4, 8), hole_width_range=(4, 8), p=0.3),
        A.Normalize(), ToTensorV2()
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
# 4. ENGINE DE ANTRENARE (ACTUALIZAT)
# ==========================================
def train_model(model, train_dl, val_dl, name, learning_rate, use_mixup=False, save_path=None, csv_name=None,
                class_names=None):
    print(f"\n🚀 Start {name} | LR: {learning_rate} | Mixup: {use_mixup}")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, steps_per_epoch=len(train_dl),
                                              epochs=EPOCHS)

    history_data = []
    best_acc = 0.0

    # Pentru matricea de confuzie (la finalul antrenării)
    final_val_preds = []
    final_val_targets = []

    for epoch in range(EPOCHS):
        # --- TRAIN ---
        model.train()
        train_loss_sum = 0
        train_preds_all = []
        train_targets_all = []

        for X, y in train_dl:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()

            if use_mixup and np.random.random() < 0.5:
                inputs, targets_a, targets_b, lam = mixup_data(X, y, alpha=0.4)
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
                outputs = model(X)
                loss = criterion(outputs, y)

            loss.backward()
            optimizer.step()
            scheduler.step()

            train_loss_sum += loss.item() * X.size(0)

            # Colectam predictiile hard pentru metrici
            _, pred = outputs.max(1)
            train_preds_all.extend(pred.cpu().numpy())
            train_targets_all.extend(y.cpu().numpy())

        # Calcul Metrici Train
        tr_acc, tr_prec, tr_rec, tr_f1 = calculate_metrics(train_targets_all, train_preds_all)
        tr_loss = train_loss_sum / len(train_targets_all)

        # --- VALIDARE ---
        model.eval()
        val_loss_sum = 0
        val_preds_all = []
        val_targets_all = []

        with torch.no_grad():
            for X, y in val_dl:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                loss = criterion(out, y)
                val_loss_sum += loss.item() * X.size(0)

                _, pred = out.max(1)
                val_preds_all.extend(pred.cpu().numpy())
                val_targets_all.extend(y.cpu().numpy())

        # Calcul Metrici Test
        val_acc, val_prec, val_rec, val_f1 = calculate_metrics(val_targets_all, val_preds_all)
        val_loss = val_loss_sum / len(val_targets_all)

        # Salvare istoric conform cerinței
        history_data.append({
            'Epoch': epoch + 1,
            'Train_Loss': tr_loss,
            'Train_Acc': tr_acc,
            'Train_Prec': tr_prec,
            'Train_Rec': tr_rec,
            'Train_F1': tr_f1,
            'Test_Loss': val_loss,
            'Test_Acc': val_acc,
            'Test_Prec': val_prec,
            'Test_Rec': val_rec,
            'Test_F1': val_f1,
            'Model': name
        })

        # Salvare cel mai bun model
        if val_acc > best_acc:
            best_acc = val_acc
            if save_path:
                torch.save(model.state_dict(), save_path)
            # Salvăm predicțiile celei mai bune epoci pentru CM
            final_val_preds = val_preds_all
            final_val_targets = val_targets_all

        if (epoch + 1) % 5 == 0:
            print(f"Ep {epoch + 1} | Tr_F1: {tr_f1:.3f} | Val_F1: {val_f1:.3f} | Val_Acc: {val_acc:.1%}")

    # Generare Matrice de Confuzie (pentru cea mai bună epocă)
    if class_names:
        plot_confusion_matrix(final_val_targets, final_val_preds, class_names, name)

    # Salvare CSV
    df = pd.DataFrame(history_data)
    if csv_name:
        csv_path = os.path.join(CSV_SAVE_DIR, csv_name)
        df.to_csv(csv_path, index=False)
        print(f"💾 CSV salvat: {csv_path}")

    return df, best_acc


# ==========================================
# 5. DATA LOADING HELPER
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


def load_images_from_folder(base_path, active_classes):
    data, labels = [], []
    for idx, cls in enumerate(active_classes):
        possible_names = [cls, cls.lower(), str(idx), str(idx + 1)]
        found_path = None
        for name in possible_names:
            p = os.path.join(base_path, name)
            if os.path.exists(p):
                found_path = p;
                break

        if not found_path:  # Cautare recursiva
            matches = []
            for name in possible_names:
                matches.extend(glob(os.path.join(base_path, "**", name), recursive=True))
            matches = [m for m in matches if os.path.isdir(m)]
            if matches: found_path = matches[0]

        if found_path:
            files = []
            for ext in EXTENSIONS: files.extend(glob(os.path.join(found_path, "**", ext), recursive=True))
            for f in files:
                try:
                    img = cv2.imread(f)
                    if img is None: continue
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    data.append(img)
                    labels.append(idx)
                except:
                    pass
    return np.array(data), np.array(labels)


def prepare_dataloaders(X_train, y_train, X_val, y_val, dataset_type='cnn', batch_size=64):
    if dataset_type == 'hog':
        ds_tr = HOG_MLP_Dataset(X_train, y_train, augment=True)
        ds_val = HOG_MLP_Dataset(X_val, y_val, augment=False)
    else:
        ds_tr = CNN_Dataset(X_train, y_train, get_aug_transforms('train'))
        ds_val = CNN_Dataset(X_val, y_val, get_clean_transforms('val'))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=batch_size)
    return dl_tr, dl_val


# ==========================================
# 6. MAIN
# ==========================================
if __name__ == "__main__":

    # --- 1. PRE-ANTRENARE IMAGEBITS (SOURCE) ---
    path_mlp_src = os.path.join(MODEL_SAVE_DIR, "best_MLP_Augmented.pth")
    path_cnn_src = os.path.join(MODEL_SAVE_DIR, "best_CNN_Augmented.pth")

    exists_mlp = os.path.exists(path_mlp_src)
    exists_cnn = os.path.exists(path_cnn_src)

    if not (exists_mlp and exists_cnn):
        print(f"\n⚠️ Modelele Source lipsesc. Antrenare ImageBits...")
        root_src = extract_dataset(SOURCE_DATASET)
        train_d, test_d = find_deep_folders(root_src)

        if train_d and test_d:
            X_src, y_src = load_images_from_folder(train_d, CLASSES_IMAGEBITS)
            X_src_test, y_src_test = load_images_from_folder(test_d, CLASSES_IMAGEBITS)
            X_total = np.concatenate([X_src, X_src_test])
            y_total = np.concatenate([y_src, y_src_test])
        else:
            X_total, y_total = load_images_from_folder(root_src, CLASSES_IMAGEBITS)

        if len(X_total) > 0:
            idx = np.arange(len(X_total))
            np.random.shuffle(idx)
            split = int(0.85 * len(X_total))
            X_tr_src, y_tr_src = X_total[idx[:split]], y_total[idx[:split]]
            X_val_src, y_val_src = X_total[idx[split:]], y_total[idx[split:]]

            # MLP Source
            dl_tr, dl_val = prepare_dataloaders(X_tr_src, y_tr_src, X_val_src, y_val_src, 'hog')
            dummy_x, _ = dl_tr.dataset[0]
            model = HOG_MLP(len(CLASSES_IMAGEBITS), dummy_x.shape[0]).to(DEVICE)
            train_model(model, dl_tr, dl_val, "MLP_Source_Train", LR_SCRATCH, False,
                        path_mlp_src, "rezultate_MLP_ImageBits_Source.csv", CLASSES_IMAGEBITS)

            # CNN Source
            dl_tr, dl_val = prepare_dataloaders(X_tr_src, y_tr_src, X_val_src, y_val_src, 'cnn')
            model = ResNet9(3, len(CLASSES_IMAGEBITS)).to(DEVICE)
            train_model(model, dl_tr, dl_val, "CNN_Source_Train", LR_SCRATCH, True,
                        path_cnn_src, "rezultate_CNN_ImageBits_Source.csv", CLASSES_IMAGEBITS)
            del X_total, y_total, model
        else:
            print("❌ Eroare ImageBits!");
            exit()
    else:
        print("\n✅ Modele ImageBits detectate.")

    # --- 2. TRANSFER LEARNING LAND PATCHES (TARGET) ---
    print(f"\n🌍 Încărcare Target: {TARGET_DATASET}...")
    root_target = extract_dataset(TARGET_DATASET)
    train_path, val_path = find_deep_folders(root_target)

    if train_path and val_path:
        X_train, y_train = load_images_from_folder(train_path, CLASSES_LAND)
        X_val, y_val = load_images_from_folder(val_path, CLASSES_LAND)
    else:
        X_all, y_all = load_images_from_folder(root_target, CLASSES_LAND)
        indices = np.arange(len(X_all))
        np.random.shuffle(indices)
        split = int(0.85 * len(X_all))
        X_train, y_train = X_all[indices[:split]], y_all[indices[:split]]
        X_val, y_val = X_all[indices[split:]], y_all[indices[split:]]

    if len(X_train) == 0: print("❌ Target Gol!"); exit()

    results = {}

    # --- EXPERIMENT MLP ---
    print("\n🔹 --- MLP ---")
    dl_tr, dl_val = prepare_dataloaders(X_train, y_train, X_val, y_val, 'hog')
    dummy_x, _ = dl_tr.dataset[0]
    hog_dim = dummy_x.shape[0]

    # Scratch
    model = HOG_MLP(len(CLASSES_LAND), hog_dim).to(DEVICE)
    df_s, _ = train_model(model, dl_tr, dl_val, "MLP_Land_Scratch", LR_SCRATCH,
                          csv_name="rezultate_MLP_Land_Scratch.csv", class_names=CLASSES_LAND)

    # FineTune
    model = HOG_MLP(len(CLASSES_LAND), hog_dim).to(DEVICE)
    state_dict = torch.load(path_mlp_src, map_location=DEVICE)
    # Ajustare ultimul layer dacă dimensiunile diferă (deși aici sunt ambele 10 clase, e safer)
    if state_dict['net.8.weight'].shape[0] != len(CLASSES_LAND):
        del state_dict['net.8.weight']
        del state_dict['net.8.bias']
        model.load_state_dict(state_dict, strict=False)
    else:
        model.load_state_dict(state_dict)

    df_ft, _ = train_model(model, dl_tr, dl_val, "MLP_Land_FineTune", LR_FINETUNE,
                           csv_name="rezultate_MLP_Land_FineTune.csv", class_names=CLASSES_LAND)

    results['MLP_Scratch'] = df_s
    results['MLP_FineTune'] = df_ft

    # --- EXPERIMENT CNN ---
    print("\n🔹 --- CNN ---")
    dl_tr, dl_val = prepare_dataloaders(X_train, y_train, X_val, y_val, 'cnn')

    # Scratch
    model = ResNet9(3, len(CLASSES_LAND)).to(DEVICE)
    df_cs, _ = train_model(model, dl_tr, dl_val, "CNN_Land_Scratch", LR_SCRATCH, True,
                           csv_name="rezultate_CNN_Land_Scratch.csv", class_names=CLASSES_LAND)

    # FineTune
    model = ResNet9(3, len(CLASSES_LAND)).to(DEVICE)
    state_dict = torch.load(path_cnn_src, map_location=DEVICE)
    # Ajustare classifier
    if state_dict['classifier.3.weight'].shape[0] != len(CLASSES_LAND):
        del state_dict['classifier.3.weight']
        del state_dict['classifier.3.bias']
        model.load_state_dict(state_dict, strict=False)
    else:
        model.load_state_dict(state_dict)

    df_cft, _ = train_model(model, dl_tr, dl_val, "CNN_Land_FineTune", LR_FINETUNE, True,
                            csv_name="rezultate_CNN_Land_FineTune.csv", class_names=CLASSES_LAND)

    results['CNN_Scratch'] = df_cs
    results['CNN_FineTune'] = df_cft

    # Plot final
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(results['MLP_Scratch']['Epoch'], results['MLP_Scratch']['Test_Acc'], 'r--', label='MLP Scratch')
    plt.plot(results['MLP_FineTune']['Epoch'], results['MLP_FineTune']['Test_Acc'], 'r-', label='MLP FineTune')
    plt.title("MLP Transfer Learning");
    plt.legend();
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(results['CNN_Scratch']['Epoch'], results['CNN_Scratch']['Test_Acc'], 'b--', label='CNN Scratch')
    plt.plot(results['CNN_FineTune']['Epoch'], results['CNN_FineTune']['Test_Acc'], 'b-', label='CNN FineTune')
    plt.title("CNN Transfer Learning");
    plt.legend();
    plt.grid(True, alpha=0.3)

    plt.savefig("rezultate_finale_grafic.png")
    plt.show()
    print("\n✅ Gata! Verifică folderele Rezultate_CSV și Rezultate_Imagini.")