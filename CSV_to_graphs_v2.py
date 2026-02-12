'''import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import numpy as np

# ==========================================
# CONFIGURARE CĂI
# ==========================================
"""DIRECTORIES = {
    "ImageBits": "CSV_imagebits",
    "LandPatches": "CSV_land_patches"
}"""

DIRECTORIES = {
    "ImageBits": "CSV_imagebits_800_500",
    "LandPatches": "CSV_land_patches_800_500"
}


OUTPUT_DIR = "Poze/Grafice_image_recognition_800_500"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Setare stil vizual
sns.set(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

# Culori standardizate pentru consistență
COLORS = {"CNN": "#1f77b4", "MLP": "#d62728"}  # Albastru / Rosu


# ==========================================
# FUNCȚII UTILITARE
# ==========================================

def get_label_info(filename):
    filename = os.path.basename(filename)
    if "cnn" in filename.lower():
        model = "CNN"
    elif "mlp" in filename.lower():
        model = "MLP"
    else:
        model = "Unknown"

    if "cu_augmentari" in filename.lower():
        aug = "Cu Aug"
        linestyle = "-"
        is_aug = True
    else:
        aug = "Fara Aug"
        linestyle = "--"
        is_aug = False

    return model, aug, linestyle, is_aug


# ==========================================
# FUNCȚII DE PLOTARE (EXISTENTE + NOI)
# ==========================================

def plot_metric_comparison(dataset_name, data_list, metric_col, title_suffix, ylabel):
    """Grafic liniar comparativ (Train sau Val)."""
    plt.figure(figsize=(10, 6))

    for item in data_list:
        df = item['df']
        label = f"{item['model']} ({item['aug']})"
        color = COLORS.get(item['model'], "black")
        plt.plot(df['Epoch'], df[metric_col], label=label, color=color, linestyle=item['style'], linewidth=2)

    plt.title(f"Comparație {title_suffix} - {dataset_name}", fontsize=14)
    plt.xlabel("Epocă")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(OUTPUT_DIR, f"{dataset_name}_Comparatie_{metric_col}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_train_vs_val_grid(dataset_name, data_list):
    """Matrice 2x2 pentru Overfitting Analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Analiză Overfitting (Train vs Val) - {dataset_name}", fontsize=16)
    axes = axes.flatten()

    for i, item in enumerate(data_list):
        if i >= 4: break
        ax = axes[i]
        df = item['df']

        ax.plot(df['Epoch'], df['Train_Loss'], label="Train Loss", color="orange", linestyle="--")
        ax.plot(df['Epoch'], df['Val_Loss'], label="Val Loss", color="purple", linewidth=2)

        ax.set_title(f"{item['model']} - {item['aug']}", fontweight='bold')
        ax.set_xlabel("Epocă")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, f"{dataset_name}_Overfitting_Grid.png"), dpi=300)
    plt.close()


# --- GRAFICE NOI ---

def plot_generalization_gap(dataset_name, data_list):
    """
    NOU: Plotează diferența dintre Train Acc și Val Acc.
    Gap mare = Overfitting. Gap mic = Generalizare bună.
    """
    plt.figure(figsize=(10, 6))

    for item in data_list:
        df = item['df']
        # Calculăm gap-ul
        gap = df['Train_Acc'] - df['Val_Acc']

        label = f"{item['model']} ({item['aug']})"
        color = COLORS.get(item['model'], "black")

        plt.plot(df['Epoch'], gap, label=label, color=color, linestyle=item['style'], linewidth=2)

    plt.axhline(0, color='black', linewidth=1, linestyle=':')  # Linia de 0 ideală
    plt.title(f"Generalization Gap (Train Acc - Val Acc) - {dataset_name}", fontsize=14)
    plt.xlabel("Epocă")
    plt.ylabel("Diferență Acuratețe (Mai mic = Mai bine)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(OUTPUT_DIR, f"{dataset_name}_Generalization_Gap.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_best_performance_bar(dataset_name, data_list):
    """
    NOU: Barplot cu cea mai bună acuratețe atinsă de fiecare model.
    """
    names = []
    scores = []
    colors_mapped = []

    for item in data_list:
        best_acc = item['df']['Val_Acc'].max()
        names.append(f"{item['model']}\n{item['aug']}")
        scores.append(best_acc)
        colors_mapped.append(COLORS.get(item['model']))

    plt.figure(figsize=(8, 6))
    bars = plt.bar(names, scores, color=colors_mapped, alpha=0.8, edgecolor='black')

    # Adăugăm valoarea exactă deasupra barei
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.01, f"{yval:.1%}", ha='center', va='bottom',
                 fontweight='bold')

    plt.ylim(0, 1.05)  # Să avem loc pentru text
    plt.title(f"Top Performanță (Max Val Acc) - {dataset_name}", fontsize=14)
    plt.ylabel("Acuratețe Maximă")
    plt.grid(axis='y', alpha=0.3)

    plt.savefig(os.path.join(OUTPUT_DIR, f"{dataset_name}_Best_Performance_Bar.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_augmentation_impact(dataset_name, data_list):
    """
    NOU: Două grafice alăturate (Subplot) pentru a izola efectul augmentării per arhitectură.
    Stânga: MLP (Aug vs No-Aug). Dreapta: CNN (Aug vs No-Aug).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    fig.suptitle(f"Impactul Augmentării per Model - {dataset_name}", fontsize=16)

    models = ["MLP", "CNN"]

    for i, model_type in enumerate(models):
        ax = axes[i]
        # Filtrăm datele doar pentru modelul curent
        relevant_data = [d for d in data_list if d['model'] == model_type]

        for item in relevant_data:
            df = item['df']
            label = item['aug']
            style = item['style']
            # Folosim o culoare fixă per model, dar stil diferit
            ax.plot(df['Epoch'], df['Val_Acc'], label=label, color=COLORS[model_type], linestyle=style, linewidth=2.5)

        ax.set_title(f"Arhitectura {model_type}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Epocă")
        ax.set_ylabel("Val Acc") if i == 0 else None
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, f"{dataset_name}_Augmentation_Impact.png"), dpi=300)
    plt.close()


# ==========================================
# MAIN
# ==========================================

def process_datasets():
    print(f"🚀 Generare grafice extinse în: {OUTPUT_DIR}\n")

    for dataset_name, folder_path in DIRECTORIES.items():
        print(f"📂 Procesez: {dataset_name}...")

        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        if not csv_files: continue

        dataset_data = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                df.columns = [c.strip() for c in df.columns]  # Curățare nume coloane

                model, aug, style, is_aug = get_label_info(csv_file)
                dataset_data.append({
                    'df': df, 'model': model, 'aug': aug, 'style': style, 'is_aug': is_aug
                })
            except Exception as e:
                print(f"Eroare: {e}")

        dataset_data.sort(key=lambda x: x['model'])  # Sortare pentru culori consistente

        if dataset_data:
            # 1. Comparatie Acuratete Validare (Standard)
            plot_metric_comparison(dataset_name, dataset_data, 'Val_Acc', 'Acuratețe Validare', 'Acuratețe')

            # 2. Comparatie Acuratete Train (NOU - cat de repede invata)
            plot_metric_comparison(dataset_name, dataset_data, 'Train_Acc', 'Acuratețe Antrenare', 'Acuratețe')

            # 3. Comparatie Loss Validare (Standard)
            plot_metric_comparison(dataset_name, dataset_data, 'Val_Loss', 'Loss Validare', 'Loss')

            # 4. Overfitting Grid (Standard)
            plot_train_vs_val_grid(dataset_name, dataset_data)

            # 5. Generalization Gap (NOU - Overfitting explicit)
            plot_generalization_gap(dataset_name, dataset_data)

            # 6. Best Performance Bar (NOU - Leaderboard)
            plot_best_performance_bar(dataset_name, dataset_data)

            # 7. Impact Augmentare Side-by-Side (NOU)
            plot_augmentation_impact(dataset_name, dataset_data)

        print(f"   [OK] {dataset_name} finalizat.")


if __name__ == "__main__":
    process_datasets()
    print(f"\n✅ Gata! Ai 7 tipuri de grafice pentru fiecare dataset în '{OUTPUT_DIR}'.")'''

'''import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import numpy as np

# ==========================================
# CONFIGURARE CĂI
# ==========================================
INPUT_DIR = "CSV_Sentimente"
OUTPUT_DIR = "Poze/Grafice_Sentimente"

# Creăm folderul de output
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Setare stil vizual
sns.set(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

# Culori specifice pentru Sentiment Analysis
COLORS = {"LSTM": "#1f77b4", "RNN": "#d62728"}  # Albastru / Rosu


# ==========================================
# FUNCȚII UTILITARE
# ==========================================

def get_label_info(filename):
    """Detectează modelul și tipul de augmentare din numele fișierului."""
    filename = os.path.basename(filename)

    # Determinare Model
    if "lstm" in filename.lower():
        model = "LSTM"
    elif "rnn" in filename.lower():
        model = "RNN"
    else:
        model = "Unknown"

    # Determinare Augmentare
    if "cu_augmentare" in filename.lower():
        aug = "Cu Aug"
        linestyle = "-"
        is_aug = True
    else:
        aug = "Fara Aug"
        linestyle = "--"
        is_aug = False

    return model, aug, linestyle, is_aug


# ==========================================
# FUNCȚII DE PLOTARE
# ==========================================

def plot_metric_comparison(data_list, metric_col, title_suffix, ylabel):
    plt.figure(figsize=(10, 6))
    for item in data_list:
        df = item['df']
        label = f"{item['model']} ({item['aug']})"
        color = COLORS.get(item['model'], "black")
        plt.plot(df['Epoch'], df[metric_col], label=label, color=color, linestyle=item['style'], linewidth=2)

    plt.title(f"Comparație {title_suffix}", fontsize=14)
    plt.xlabel("Epocă")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(OUTPUT_DIR, f"Sentiment_Comparatie_{metric_col}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_train_vs_val_grid(data_list):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Analiză Overfitting (Train vs Val Loss)", fontsize=16)
    axes = axes.flatten()

    for i, item in enumerate(data_list):
        if i >= 4: break
        ax = axes[i]
        df = item['df']

        ax.plot(df['Epoch'], df['Train_Loss'], label="Train Loss", color="orange", linestyle="--")
        ax.plot(df['Epoch'], df['Val_Loss'], label="Val Loss", color="purple", linewidth=2)

        ax.set_title(f"{item['model']} - {item['aug']}", fontweight='bold')
        ax.set_xlabel("Epocă")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, f"Sentiment_Overfitting_Grid.png"), dpi=300)
    plt.close()


def plot_generalization_gap(data_list):
    plt.figure(figsize=(10, 6))
    for item in data_list:
        df = item['df']
        gap = df['Train_Acc'] - df['Val_Acc']
        label = f"{item['model']} ({item['aug']})"
        color = COLORS.get(item['model'], "black")
        plt.plot(df['Epoch'], gap, label=label, color=color, linestyle=item['style'], linewidth=2)

    plt.axhline(0, color='black', linewidth=1, linestyle=':')
    plt.title(f"Generalization Gap (Train Acc - Val Acc)", fontsize=14)
    plt.xlabel("Epocă")
    plt.ylabel("Diferență Acuratețe (Mai mic = Mai bine)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, f"Sentiment_Generalization_Gap.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_best_performance_bar(data_list):
    names = []
    scores = []
    colors_mapped = []

    for item in data_list:
        best_acc = item['df']['Val_Acc'].max()
        names.append(f"{item['model']}\n{item['aug']}")
        scores.append(best_acc)
        colors_mapped.append(COLORS.get(item['model']))

    plt.figure(figsize=(8, 6))
    bars = plt.bar(names, scores, color=colors_mapped, alpha=0.8, edgecolor='black')

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.005, f"{yval:.1%}", ha='center', va='bottom',
                 fontweight='bold')

    plt.ylim(0, max(scores) * 1.1)
    plt.title(f"Top Performanță (Max Test Acc)", fontsize=14)
    plt.ylabel("Acuratețe Maximă")
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, f"Sentiment_Best_Performance_Bar.png"), dpi=300, bbox_inches='tight')
    plt.close()


def plot_augmentation_impact(data_list):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    fig.suptitle(f"Impactul Augmentării per Model (RNN vs LSTM)", fontsize=16)

    models = ["RNN", "LSTM"]

    for i, model_type in enumerate(models):
        ax = axes[i]
        relevant_data = [d for d in data_list if d['model'] == model_type]

        if not relevant_data:
            continue

        for item in relevant_data:
            df = item['df']
            label = item['aug']
            style = item['style']
            ax.plot(df['Epoch'], df['Val_Acc'], label=label, color=COLORS[model_type], linestyle=style, linewidth=2.5)

        ax.set_title(f"Arhitectura {model_type}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Epocă")
        ax.set_ylabel("Test Acc") if i == 0 else None
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, f"Sentiment_Augmentation_Impact.png"), dpi=300)
    plt.close()


# ==========================================
# MAIN LOOP
# ==========================================

def process_sentiment_data():
    print(f"🚀 Începere generare grafice SENTIMENT în: {OUTPUT_DIR}\n")

    if not os.path.exists(INPUT_DIR):
        print(f"⚠️ Eroare: Folderul {INPUT_DIR} nu există!")
        return

    csv_files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
    if not csv_files:
        print(f"⚠️ Niciun CSV găsit în {INPUT_DIR}.")
        return

    dataset_data = []

    # Hartă pentru redenumirea coloanelor (în caz că difera în CSV-urile tale)
    # Convertim totul la standardul: Val_Acc, Val_Loss, Train_Acc, Train_Loss
    column_mapping = {
        'test_acc': 'Val_Acc',
        'test_loss': 'Val_Loss',
        'train_acc': 'Train_Acc',
        'train_loss': 'Train_Loss',
        'epoch': 'Epoch'
    }

    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            # Standardizare nume coloane (lowercase -> CamelCase mapping)
            df.rename(columns=column_mapping, inplace=True)

            # Verificare dacă coloanele există
            if 'Val_Acc' not in df.columns:
                # Fallback: poate coloanele sunt deja scrise cu litere mari sau au alt format
                # Încercăm să le găsim case-insensitive
                df.columns = [c.lower() for c in df.columns]
                df.rename(columns=column_mapping, inplace=True)

            model, aug, style, is_aug = get_label_info(csv_file)

            dataset_data.append({
                'df': df,
                'model': model,
                'aug': aug,
                'style': style,
                'is_aug': is_aug,
                'filename': os.path.basename(csv_file)
            })
            print(f"   [Load] Încărcat: {os.path.basename(csv_file)} -> Model: {model}")

        except Exception as e:
            print(f"❌ Eroare la citirea {csv_file}: {e}")

    # Sortăm lista: RNN primele, apoi LSTM
    dataset_data.sort(key=lambda x: x['model'], reverse=True)

    if dataset_data:
        # 1. Comparatie Acuratete Test
        plot_metric_comparison(dataset_data, 'Val_Acc', 'Acuratețe Test (RNN vs LSTM)', 'Acuratețe')

        # 2. Comparatie Acuratete Train
        plot_metric_comparison(dataset_data, 'Train_Acc', 'Acuratețe Antrenare', 'Acuratețe')

        # 3. Comparatie Loss Test
        plot_metric_comparison(dataset_data, 'Val_Loss', 'Loss Test (RNN vs LSTM)', 'Loss')

        # 4. Grid Overfitting
        plot_train_vs_val_grid(dataset_data)

        # 5. Generalization Gap
        plot_generalization_gap(dataset_data)

        # 6. Best Performance Bar
        plot_best_performance_bar(dataset_data)

        # 7. Impact Augmentare Side-by-Side
        plot_augmentation_impact(dataset_data)

    print(f"\n✅ Gata! Cele 7 grafice de Sentiment Analysis sunt în '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    process_sentiment_data()'''

'''import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import numpy as np

# ==========================================
# 1. CONFIGURARE
# ==========================================
INPUT_DIR = "CSV_MLP_no_Hog_800_500"
OUTPUT_DIR = "Poze/Grafice_MLP_no_hog_800_500"

# Creăm folderul de output
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Setare stil vizual
sns.set(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

# Configurare Stiluri pentru cele 4 variante
STYLES = {
    ("ImageBits", True): {"color": "#1f77b4", "style": "-", "label": "ImageBits (Cu Aug)"},  # Albastru Solid
    ("ImageBits", False): {"color": "#aec7e8", "style": "--", "label": "ImageBits (Fara Aug)"},
    # Albastru Deschis Punctat
    ("LandPatches", True): {"color": "#d62728", "style": "-", "label": "LandPatches (Cu Aug)"},  # Rosu Solid
    ("LandPatches", False): {"color": "#ff9896", "style": "--", "label": "LandPatches (Fara Aug)"}
    # Rosu Deschis Punctat
}


# ==========================================
# 2. ÎNCĂRCARE DATE
# ==========================================

def parse_filename(filepath):
    filename = os.path.basename(filepath).lower()

    if "imagebits" in filename:
        dataset = "ImageBits"
    elif "land_patches" in filename:
        dataset = "LandPatches"
    else:
        dataset = "Unknown"

    if "cu_augmentari" in filename:
        has_aug = True
    else:
        has_aug = False

    return dataset, has_aug


def load_all_data():
    if not os.path.exists(INPUT_DIR):
        print(f"❌ Eroare: Nu găsesc folderul '{INPUT_DIR}'")
        return []

    files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
    all_data = []

    print(f"📂 Am găsit {len(files)} fișiere CSV...")

    for f in files:
        try:
            df = pd.read_csv(f)
            df.columns = [c.strip() for c in df.columns]

            dataset, has_aug = parse_filename(f)

            # Obținem stilul predefinit
            style_cfg = STYLES.get((dataset, has_aug), {"color": "black", "style": ":", "label": "Unknown"})

            all_data.append({
                'df': df,
                'dataset': dataset,
                'has_aug': has_aug,
                'label': style_cfg['label'],
                'color': style_cfg['color'],
                'style': style_cfg['style']
            })

        except Exception as e:
            print(f"⚠️ Eroare la citirea {f}: {e}")

    # Sortăm pentru o legendă consistentă: ImageBits primele, apoi LandPatches
    all_data.sort(key=lambda x: (x['dataset'], not x['has_aug']))
    return all_data


# ==========================================
# 3. FUNCȚII PLOTARE (COMBINATE)
# ==========================================

def plot_combined_metric(data_list, metric_col, title, filename):
    plt.figure(figsize=(12, 7))

    for item in data_list:
        df = item['df']
        # Linie mai groasă pentru Augmentare
        lw = 2.5 if item['has_aug'] else 1.5

        plt.plot(df['Epoch'], df[metric_col],
                 label=item['label'],
                 color=item['color'],
                 linestyle=item['style'],
                 linewidth=lw)

    plt.title(f"Comparație Globală - {title}", fontsize=15)
    plt.xlabel("Epocă")
    plt.ylabel(title)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_combined_overfitting_grid(data_list):
    # Vrem un grid 2x2:
    # Rând 1: ImageBits (Fara / Cu)
    # Rând 2: LandPatches (Fara / Cu)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Analiză Overfitting (Train vs Val) - Toate Experimentele", fontsize=18)

    # Organizăm datele într-o structură ușor de accesat
    data_map = {(d['dataset'], d['has_aug']): d for d in data_list}

    # Configurație Grid
    grid_cfg = [
        ("ImageBits", False, axes[0, 0]), ("ImageBits", True, axes[0, 1]),
        ("LandPatches", False, axes[1, 0]), ("LandPatches", True, axes[1, 1])
    ]

    for dataset, has_aug, ax in grid_cfg:
        item = data_map.get((dataset, has_aug))
        if item:
            df = item['df']
            ax.plot(df['Epoch'], df['Train_Loss'], label="Train Loss", color="orange", linestyle="--")
            ax.plot(df['Epoch'], df['Val_Loss'], label="Val Loss", color="purple", linewidth=2)

            title = f"{dataset} - {('Cu Augmentare' if has_aug else 'Fara Augmentare')}"
            ax.set_title(title, fontweight='bold', fontsize=12)
            ax.set_xlabel("Epocă")
            ax.set_ylabel("Loss")
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.set_visible(False)  # Ascundem dacă lipsește vreun fișier

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "Combined_Overfitting_Grid.png"), dpi=300)
    plt.close()


def plot_combined_gap(data_list):
    plt.figure(figsize=(12, 7))

    for item in data_list:
        df = item['df']
        gap = df['Train_Acc'] - df['Val_Acc']

        plt.plot(df['Epoch'], gap,
                 label=item['label'],
                 color=item['color'],
                 linestyle=item['style'],
                 linewidth=2)

    plt.axhline(0, color='black', linewidth=1, linestyle=':')
    plt.title("Generalization Gap (Train Acc - Val Acc) - Toate Modelele", fontsize=15)
    plt.xlabel("Epocă")
    plt.ylabel("Gap (Mai mic = Mai bine)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(OUTPUT_DIR, "Combined_Generalization_Gap.png"), dpi=300)
    plt.close()


def plot_combined_barplot(data_list):
    names = []
    scores = []
    colors = []

    for item in data_list:
        best_acc = item['df']['Val_Acc'].max()
        names.append(item['label'].replace("ImageBits", "ImageBits").replace("LandPatches", "Land_Patches"))  # Scurtăm numele
        scores.append(best_acc)
        colors.append(item['color'])

    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, scores, color=colors, alpha=0.85, edgecolor='black')

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.01, f"{yval:.1%}", ha='center', va='bottom',
                 fontweight='bold', fontsize=12)

    plt.ylim(0, max(scores) * 1.15)
    plt.title("Top Performanță (Max Accuracy) - Clasament Final", fontsize=15)
    plt.ylabel("Acuratețe Maximă")
    plt.grid(axis='y', alpha=0.3)

    plt.savefig(os.path.join(OUTPUT_DIR, "Combined_Best_Performance_Bar.png"), dpi=300)
    plt.close()


def plot_impact_lines(data_list):
    """Grafic special care arată doar liniile de acuratețe Val pentru a vedea impactul."""
    plt.figure(figsize=(12, 7))

    for item in data_list:
        df = item['df']
        lw = 3 if item['has_aug'] else 1.5  # Evidențiem augmentarea
        alpha = 1.0 if item['has_aug'] else 0.6  # Facem liniile fara aug mai sterse

        plt.plot(df['Epoch'], df['Val_Acc'],
                 label=item['label'],
                 color=item['color'],
                 linestyle=item['style'],
                 linewidth=lw,
                 alpha=alpha)

    plt.title("Impactul Augmentării asupra Acurateței de Validare", fontsize=15)
    plt.xlabel("Epocă")
    plt.ylabel("Acuratețe Validare")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.savefig(os.path.join(OUTPUT_DIR, "Combined_Augmentation_Impact.png"), dpi=300)
    plt.close()


# ==========================================
# 4. MAIN
# ==========================================

def process_combined():
    print(f"🚀 Generare 7 Grafice COMBINATE în: {OUTPUT_DIR}\n")

    all_data = load_all_data()

    if not all_data:
        return

    # 1. Val Accuracy Combined
    plot_combined_metric(all_data, 'Val_Acc', 'Acuratețe Validare', 'Combined_Comparatie_Val_Acc.png')

    # 2. Train Accuracy Combined
    plot_combined_metric(all_data, 'Train_Acc', 'Acuratețe Antrenare', 'Combined_Comparatie_Train_Acc.png')

    # 3. Val Loss Combined
    plot_combined_metric(all_data, 'Val_Loss', 'Loss Validare', 'Combined_Comparatie_Val_Loss.png')

    # 4. Overfitting Grid (2x2)
    plot_combined_overfitting_grid(all_data)

    # 5. Generalization Gap Combined
    plot_combined_gap(all_data)

    # 6. Barplot Best Scores
    plot_combined_barplot(all_data)

    # 7. Impact Augmentation (Clean View)
    plot_impact_lines(all_data)

    print(f"\n✅ Gata! Ai 7 imagini care conțin toate datele.")


if __name__ == "__main__":
    process_combined()'''

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import numpy as np

# ==========================================
# 1. CONFIGURARE
# ==========================================
INPUT_DIR = "Rezultate_CSV"
OUTPUT_DIR = "Poze/Grafice_fine_tuning"

# Creăm folderul de output
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Setare stil vizual
sns.set(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})

# Configurare Stiluri pentru TOATE combinațiile posibile
# Format: (Dataset, Model, Augmentare) -> stil
STYLES = {
    # ImageBits CNN
    ("ImageBits", "CNN", True): {"color": "#1f77b4", "style": "-", "marker": "o"},  # Albastru închis solid
    ("ImageBits", "CNN", False): {"color": "#aec7e8", "style": "--", "marker": "s"},  # Albastru deschis punctat

    # ImageBits MLP
    ("ImageBits", "MLP", True): {"color": "#2ca02c", "style": "-", "marker": "^"},  # Verde închis solid
    ("ImageBits", "MLP", False): {"color": "#98df8a", "style": "--", "marker": "v"},  # Verde deschis punctat

    # LandPatches CNN
    ("LandPatches", "CNN", True): {"color": "#d62728", "style": "-", "marker": "D"},  # Roșu închis solid
    ("LandPatches", "CNN", False): {"color": "#ff9896", "style": "--", "marker": "X"},  # Roșu deschis punctat

    # LandPatches MLP
    ("LandPatches", "MLP", True): {"color": "#ff7f0e", "style": "-", "marker": "p"},  # Portocaliu închis solid
    ("LandPatches", "MLP", False): {"color": "#ffbb78", "style": "--", "marker": "h"},  # Portocaliu deschis punctat
}


# ==========================================
# 2. ÎNCĂRCARE DATE
# ==========================================

def parse_filename(filepath):
    filename = os.path.basename(filepath).lower()

    # 1. Identificare Model
    if "cnn" in filename:
        model = "CNN"
    elif "mlp" in filename:
        model = "MLP"
    else:
        model = "Unknown"

    # 2. Identificare Dataset
    if "imagebits" in filename:
        dataset = "ImageBits"
    elif "land_patches" in filename or "landpatches" in filename:
        dataset = "LandPatches"
    else:
        dataset = "Unknown"

    # 3. Identificare Augmentare (Singular sau Plural)
    if "cu_augmentare" in filename or "cu_augmentari" in filename:
        has_aug = True
    else:
        has_aug = False

    return dataset, has_aug, model


def load_all_data():
    if not os.path.exists(INPUT_DIR):
        print(f"❌ Eroare: Nu găsesc folderul '{INPUT_DIR}'")
        return []

    files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
    all_data = []

    print(f"📂 Am găsit {len(files)} fișiere CSV...")

    for f in files:
        try:
            df = pd.read_csv(f)
            df.columns = [c.strip() for c in df.columns]

            dataset, has_aug, model = parse_filename(f)

            # Obținem stilul folosind toate 3 parametrii
            style_cfg = STYLES.get((dataset, model, has_aug), {
                "color": "black",
                "style": ":",
                "marker": "o"
            })

            # Construim label-ul complet
            aug_text = "Cu Aug" if has_aug else "Fara Aug"
            full_label = f"{dataset} {model} ({aug_text})"

            all_data.append({
                'df': df,
                'dataset': dataset,
                'has_aug': has_aug,
                'model': model,
                'label': full_label,
                'color': style_cfg['color'],
                'style': style_cfg['style'],
                'marker': style_cfg['marker'],
                'filename': os.path.basename(f)
            })

            print(f"✓ Încărcat: {os.path.basename(f)} → {full_label}")

        except Exception as e:
            print(f"⚠️ Eroare la citirea {f}: {e}")

    # Sortăm pentru o legendă consistentă
    all_data.sort(key=lambda x: (x['dataset'], x['model'], not x['has_aug']))

    print(f"\n📊 Total {len(all_data)} seturi de date încărcate:")
    for item in all_data:
        print(f"  - {item['label']}")

    return all_data


# ==========================================
# 3. FUNCȚII PLOTARE (COMBINATE)
# ==========================================

def plot_combined_metric(data_list, metric_col, title, filename):
    plt.figure(figsize=(14, 8))

    for item in data_list:
        df = item['df']
        # Linie mai groasă pentru Augmentare
        lw = 2.5 if item['has_aug'] else 1.5

        plt.plot(df['Epoch'], df[metric_col],
                 label=item['label'],
                 color=item['color'],
                 linestyle=item['style'],
                 linewidth=lw,
                 marker=item['marker'],
                 markersize=4,
                 markevery=5)  # Marcaj la fiecare 5 epoci

    plt.title(f"Comparație Globală - {title}", fontsize=16, fontweight='bold')
    plt.xlabel("Epocă", fontsize=12)
    plt.ylabel(title, fontsize=12)
    plt.legend(fontsize=10, loc='best')
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Salvat: {filename}")


def plot_combined_overfitting_grid(data_list):
    # Organizăm datele într-o structură ușor de accesat
    data_map = {}
    for d in data_list:
        key = (d['dataset'], d['model'], d['has_aug'])
        data_map[key] = d

    # Verificăm ce combinații avem
    datasets = sorted(set(d['dataset'] for d in data_list))
    models = sorted(set(d['model'] for d in data_list))

    # Creăm grid-ul în funcție de ce date avem
    n_datasets = len(datasets)
    n_cols = 2  # Cu/Fara augmentare
    n_rows = n_datasets * len(models)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    fig.suptitle("Analiză Overfitting (Train vs Val) - Toate Experimentele", fontsize=18, fontweight='bold')

    if n_rows == 1:
        axes = axes.reshape(1, -1)

    row_idx = 0
    for dataset in datasets:
        for model in models:
            for col_idx, has_aug in enumerate([False, True]):
                item = data_map.get((dataset, model, has_aug))
                ax = axes[row_idx, col_idx]

                if item:
                    df = item['df']
                    ax.plot(df['Epoch'], df['Train_Loss'], label="Train Loss",
                            color="orange", linestyle="--", linewidth=2)
                    ax.plot(df['Epoch'], df['Val_Loss'], label="Val Loss",
                            color="purple", linewidth=2.5)

                    aug_text = 'Cu Augmentare' if has_aug else 'Fara Augmentare'
                    title = f"{dataset} {model} - {aug_text}"
                    ax.set_title(title, fontweight='bold', fontsize=11)
                    ax.set_xlabel("Epocă")
                    ax.set_ylabel("Loss")
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                else:
                    ax.set_visible(False)

            row_idx += 1

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    save_path = os.path.join(OUTPUT_DIR, "Combined_Overfitting_Grid.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✓ Salvat: Combined_Overfitting_Grid.png")


def plot_combined_gap(data_list):
    plt.figure(figsize=(14, 8))

    for item in data_list:
        df = item['df']
        gap = df['Train_Acc'] - df['Val_Acc']

        lw = 2.5 if item['has_aug'] else 1.5
        plt.plot(df['Epoch'], gap,
                 label=item['label'],
                 color=item['color'],
                 linestyle=item['style'],
                 linewidth=lw,
                 marker=item['marker'],
                 markersize=4,
                 markevery=5)

    plt.axhline(0, color='black', linewidth=1.5, linestyle=':', label='Gap = 0 (Perfect)')
    plt.title("Generalization Gap (Train Acc - Val Acc) - Toate Modelele", fontsize=16, fontweight='bold')
    plt.xlabel("Epocă", fontsize=12)
    plt.ylabel("Gap (Mai mic = Mai bine)", fontsize=12)
    plt.legend(fontsize=10, loc='best')
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(OUTPUT_DIR, "Combined_Generalization_Gap.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Salvat: Combined_Generalization_Gap.png")


def plot_combined_barplot(data_list):
    names = []
    scores = []
    colors = []

    for item in data_list:
        best_acc = item['df']['Val_Acc'].max()
        names.append(item['label'])
        scores.append(best_acc)
        colors.append(item['color'])

    plt.figure(figsize=(12, 7))
    bars = plt.bar(names, scores, color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.01, f"{yval:.1%}",
                 ha='center', va='bottom', fontweight='bold', fontsize=11)

    plt.ylim(0, max(scores) * 1.15)
    plt.title("Top Performanță (Max Accuracy) - Clasament Final", fontsize=16, fontweight='bold')
    plt.ylabel("Acuratețe Maximă", fontsize=12)
    plt.xticks(rotation=25, ha='right', fontsize=10)
    plt.grid(axis='y', alpha=0.3)

    save_path = os.path.join(OUTPUT_DIR, "Combined_Best_Performance_Bar.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Salvat: Combined_Best_Performance_Bar.png")


def plot_impact_lines(data_list):
    """Grafic special care arată doar liniile de acuratețe Val pentru a vedea impactul."""
    plt.figure(figsize=(14, 8))

    for item in data_list:
        df = item['df']
        lw = 3 if item['has_aug'] else 1.5
        alpha = 1.0 if item['has_aug'] else 0.65

        plt.plot(df['Epoch'], df['Val_Acc'],
                 label=item['label'],
                 color=item['color'],
                 linestyle=item['style'],
                 linewidth=lw,
                 alpha=alpha,
                 marker=item['marker'],
                 markersize=4,
                 markevery=5)

    plt.title("Impactul Augmentării asupra Acurateței de Validare", fontsize=16, fontweight='bold')
    plt.xlabel("Epocă", fontsize=12)
    plt.ylabel("Acuratețe Validare", fontsize=12)
    plt.legend(fontsize=10, loc='best')
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(OUTPUT_DIR, "Combined_Augmentation_Impact.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Salvat: Combined_Augmentation_Impact.png")


# ==========================================
# 4. MAIN
# ==========================================

def process_combined():
    print(f"🚀 Generare 7 Grafice COMBINATE în: {OUTPUT_DIR}\n")

    all_data = load_all_data()

    if not all_data:
        print("❌ Nu am găsit date de procesat!")
        return

    print(f"\n📈 Generez graficele...\n")

    # 1. Val Accuracy Combined
    plot_combined_metric(all_data, 'Val_Acc', 'Acuratețe Validare', 'Combined_Comparatie_Val_Acc.png')

    # 2. Train Accuracy Combined
    plot_combined_metric(all_data, 'Train_Acc', 'Acuratețe Antrenare', 'Combined_Comparatie_Train_Acc.png')

    # 3. Val Loss Combined
    plot_combined_metric(all_data, 'Val_Loss', 'Loss Validare', 'Combined_Comparatie_Val_Loss.png')

    # 4. Overfitting Grid
    plot_combined_overfitting_grid(all_data)

    # 5. Generalization Gap Combined
    plot_combined_gap(all_data)

    # 6. Barplot Best Scores
    plot_combined_barplot(all_data)

    # 7. Impact Augmentation (Clean View)
    plot_impact_lines(all_data)

    print(f"\n✅ Gata! Ai 7 imagini care conțin toate datele în '{OUTPUT_DIR}'")


if __name__ == "__main__":
    process_combined()