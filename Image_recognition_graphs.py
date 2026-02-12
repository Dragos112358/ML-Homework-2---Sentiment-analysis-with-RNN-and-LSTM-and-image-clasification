import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from glob import glob
import zipfile
import seaborn as sns
from collections import Counter
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from tqdm import tqdm
from scipy.stats import entropy

from Image_recognition import DATASET_NAME

# ==========================================
# 1. CONFIGURARE
# ==========================================
#DATASET_NAME = "imagebits"  # sau "land_patches"
DATASET_NAME = "land_patches"
if DATASET_NAME == "imagebits":
    ZIP_NAME = "imagebits.zip"
    FOLDER_NAME = "dataset_imagebits"
    CLASSES = ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
    EXTENSIONS = ['*.jpg', '*.png', '*.jpeg']
else:
    ZIP_NAME = "land_patches.zip"
    FOLDER_NAME = "dataset_land_patches"
    CLASSES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
               'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
    EXTENSIONS = ['*.jpg', '*.png', '*.jpeg', '*.tif']

ROOT_PATH = FOLDER_NAME
OUTPUT_DIR = os.path.join("Poze", DATASET_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 64  # Rezolutie standard pentru analiza


# ==========================================
# 2. FUNCȚII UTILITARE
# ==========================================
def extract_dataset():
    if not os.path.exists(FOLDER_NAME):
        if os.path.exists(ZIP_NAME):
            print(f"🔄 Dezarhivare {ZIP_NAME}...")
            with zipfile.ZipFile(ZIP_NAME, 'r') as zip_ref:
                zip_ref.extractall(FOLDER_NAME)
        else:
            print(f"❌ Lipsă arhivă: {ZIP_NAME}")
            return False
    return True


def load_data():
    data = []
    labels = []
    print("🔍 Încărcare imagini pentru analiză (poate dura puțin)...")

    for class_name in tqdm(CLASSES):
        # Caută folderul indiferent de case
        possible_folders = [class_name, class_name.lower(), str(CLASSES.index(class_name) + 1)]
        files = []
        for folder in possible_folders:
            for ext in EXTENSIONS:
                files.extend(glob(os.path.join(ROOT_PATH, "**", folder, ext), recursive=True))
            if files: break

        # Luăm maxim 500 de imagini per clasă pentru viteză
        for f in files[:500]:
            img = cv2.imread(f)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                data.append(img)
                labels.append(class_name)

    return np.array(data), np.array(labels)


def save_plot(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    print(f"💾 Grafic salvat: {path}")
    plt.close()


# ==========================================
# 3. GRAFICE ORIGINALE (PĂSTRATE)
# ==========================================

def plot_class_distribution(labels):
    print("📊 1. Generare grafic distribuție...")
    plt.figure(figsize=(14, 7))
    sns.set_style("whitegrid")
    counts = Counter(labels)
    x = list(counts.keys())
    y = list(counts.values())
    ax = sns.barplot(x=x, y=y, hue=x, palette="viridis", order=CLASSES, legend=False)
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 10), textcoords='offset points', fontsize=10,
                    fontweight='bold')
    plt.title(f"Distribuția Claselor - {DATASET_NAME}", fontsize=16)
    plt.xticks(rotation=45)
    plt.ylabel("Număr Imagini")
    save_plot("1_distributie_clase.png")


def plot_intra_class_variability(data, labels):
    print("🖼️ 2. Generare grid exemple...")
    samples_per_class = 10
    fig, axes = plt.subplots(len(CLASSES), samples_per_class, figsize=(20, len(CLASSES) * 2))
    for i, cls in enumerate(CLASSES):
        idxs = np.where(labels == cls)[0]
        if len(idxs) > samples_per_class:
            idxs = np.random.choice(idxs, samples_per_class, replace=False)
        else:
            idxs = np.where(labels == cls)[0]
        for j in range(samples_per_class):
            if j < len(idxs):
                axes[i, j].imshow(data[idxs[j]])
                axes[i, j].axis('off')
                if j == 0:
                    axes[i, j].set_ylabel(cls, fontsize=12, fontweight='bold', rotation=0, ha='right', va='center')
            else:
                axes[i, j].axis('off')
    plt.suptitle(f"Variabilitate Intra-Clasă (Exemple Aleatorii)", fontsize=20)
    plt.tight_layout()
    save_plot("2_variabilitate_exemple.png")


def plot_average_images(data, labels):
    print("👻 3. Generare imagini medii...")
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    for i, cls in enumerate(CLASSES):
        idxs = np.where(labels == cls)[0]
        if len(idxs) > 0:
            class_imgs = data[idxs]
            avg_img = np.mean(class_imgs, axis=0).astype(np.uint8)
            axes[i].imshow(avg_img)
            axes[i].set_title(cls)
            axes[i].axis('off')
    plt.suptitle("Imaginea Medie per Clasă (Pattern Dominant)", fontsize=16)
    save_plot("3_imagini_medii.png")


def plot_pixel_intensity_dist(data, labels):
    print("💡 4. Generare histogramă luminozitate...")
    plt.figure(figsize=(14, 6))
    for cls in CLASSES:
        idxs = np.where(labels == cls)[0]
        if len(idxs) > 0:
            class_imgs = data[idxs]
            gray_vals = []
            subset_imgs = class_imgs[:100]
            for img in subset_imgs:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                gray_vals.extend(gray.flatten())
            if len(gray_vals) > 5000:
                gray_vals = np.random.choice(gray_vals, 5000)
            sns.kdeplot(gray_vals, label=cls, fill=True, alpha=0.1)
    plt.title("Distribuția Intensității Pixelilor (Luminozitate)", fontsize=16)
    plt.xlabel("Valoare Pixel (0=Negru, 255=Alb)")
    plt.legend()
    save_plot("4_histograma_luminozitate.png")


def plot_tsne_clusters(data, labels):
    print("🧠 5. Calculare t-SNE...")
    flat_data = data.reshape(data.shape[0], -1)
    pca = PCA(n_components=50)
    pca_result = pca.fit_transform(flat_data)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='random')
    tsne_results = tsne.fit_transform(pca_result)
    plt.figure(figsize=(12, 10))
    sns.scatterplot(
        x=tsne_results[:, 0], y=tsne_results[:, 1],
        hue=labels,
        palette=sns.color_palette("hsv", len(CLASSES)),
        legend="full",
        alpha=0.7
    )
    plt.title("t-SNE Clustering: Cât de ușor se separă clasele?", fontsize=16)
    save_plot("5_cluster_tsne.png")


# ==========================================
# 4. GRAFICE NOI (AVANSATE)
# ==========================================

def plot_edge_density(data, labels):
    print("🕸️ 6. Analiză Textură (Edge Density)...")
    edge_densities = {cls: [] for cls in CLASSES}

    # Procesăm un subset random pentru viteză
    indices = np.random.choice(len(data), min(len(data), 2000), replace=False)

    for idx in indices:
        img = data[idx]
        lbl = labels[idx]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        # Canny Edge Detection
        edges = cv2.Canny(gray, 100, 200)
        density = np.mean(edges) / 255.0  # Normalize to 0-1
        edge_densities[lbl].append(density)

    plt.figure(figsize=(14, 6))
    sns.boxplot(data=[edge_densities[cls] for cls in CLASSES], palette="coolwarm")
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=45)
    plt.title("Complexitatea Vizuală (Densitatea Muchiilor) per Clasă", fontsize=16)
    plt.ylabel("Densitate Muchii (0-1)")
    save_plot("6_edge_density_boxplot.png")


def plot_rgb_channel_means(data, labels):
    print("🎨 7. Analiză Canale RGB...")
    r_means, g_means, b_means = [], [], []

    # Calculăm media pe fiecare canal pentru fiecare clasă
    for cls in CLASSES:
        idxs = np.where(labels == cls)[0]
        if len(idxs) > 0:
            class_imgs = data[idxs]
            r_means.append(np.mean(class_imgs[:, :, :, 0]))
            g_means.append(np.mean(class_imgs[:, :, :, 1]))
            b_means.append(np.mean(class_imgs[:, :, :, 2]))
        else:
            r_means.append(0);
            g_means.append(0);
            b_means.append(0)

    x = np.arange(len(CLASSES))
    width = 0.25

    plt.figure(figsize=(15, 6))
    plt.bar(x - width, r_means, width, label='Red', color='salmon')
    plt.bar(x, g_means, width, label='Green', color='lightgreen')
    plt.bar(x + width, b_means, width, label='Blue', color='skyblue')

    plt.xticks(x, CLASSES, rotation=45)
    plt.ylabel("Intensitate Medie (0-255)")
    plt.title("Distribuția Culorilor Dominante per Clasă", fontsize=16)
    plt.legend()
    save_plot("7_rgb_channels.png")


def plot_contrast_vs_brightness(data, labels):
    print("✨ 8. Scatter Plot: Contrast vs Luminozitate...")
    brightness = []
    contrast = []
    plot_labels = []

    # Subset de 1000 puncte pentru a nu aglomera graficul
    indices = np.random.choice(len(data), min(len(data), 1000), replace=False)

    for idx in indices:
        img = data[idx]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        b = np.mean(gray)
        c = np.std(gray)

        brightness.append(b)
        contrast.append(c)
        plot_labels.append(labels[idx])

    plt.figure(figsize=(12, 8))
    sns.scatterplot(x=brightness, y=contrast, hue=plot_labels, palette="tab10", alpha=0.6)
    plt.title("Stil Fotografic: Contrast vs Luminozitate", fontsize=16)
    plt.xlabel("Luminozitate Medie")
    plt.ylabel("Contrast (Deviația Standard)")
    save_plot("8_contrast_brightness.png")


def plot_blurriness_analysis(data, labels):
    print("🌫️ 9. Analiză Claritate (Blurriness)...")
    blur_scores = {cls: [] for cls in CLASSES}

    indices = np.random.choice(len(data), min(len(data), 2000), replace=False)

    for idx in indices:
        img = data[idx]
        lbl = labels[idx]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        # Laplacian Variance is a standard metric for blur
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_scores[lbl].append(score)

    plt.figure(figsize=(14, 6))
    # Folosim log scale pentru că variația Laplacianului poate fi mare
    sns.violinplot(data=[blur_scores[cls] for cls in CLASSES], palette="pastel")
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=45)
    plt.title("Distribuția Clarității (Variance of Laplacian)", fontsize=16)
    plt.ylabel("Scor Claritate (Mai mare = Mai clar)")
    save_plot("9_blurriness_violin.png")


def plot_channel_correlation(data):
    print("🔗 10. Matricea de Corelație a Canalelor...")
    # Aplatizăm toate imaginile într-un singur array mare de pixeli
    # (N_imgs * 64 * 64, 3)
    # Folosim un subset pentru a nu exploda memoria RAM
    subset_size = 200
    if len(data) > subset_size:
        subset = data[:subset_size]
    else:
        subset = data

    pixels = subset.reshape(-1, 3)
    df = {'Red': pixels[:, 0], 'Green': pixels[:, 1], 'Blue': pixels[:, 2]}

    corr_matrix = np.corrcoef(pixels.T)

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=0, vmax=1,
                xticklabels=['Red', 'Green', 'Blue'],
                yticklabels=['Red', 'Green', 'Blue'])
    plt.title("Cât de corelate sunt culorile în dataset?", fontsize=16)
    save_plot("10_channel_correlation.png")


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    if extract_dataset():
        data, labels = load_data()

        if len(data) > 0:
            print(f"✅ Date încărcate: {data.shape} imagini.")

            # Grafice Originale
            plot_class_distribution(labels)
            plot_intra_class_variability(data, labels)
            plot_average_images(data, labels)
            plot_pixel_intensity_dist(data, labels)
            plot_tsne_clusters(data, labels)

            # Grafice Noi (Avansate)
            plot_edge_density(data, labels)
            plot_rgb_channel_means(data, labels)
            plot_contrast_vs_brightness(data, labels)
            plot_blurriness_analysis(data, labels)
            plot_channel_correlation(data)

            print(f"\n🎉 Gata! Toate cele 10 grafice au fost salvate în folderul '{OUTPUT_DIR}'")
        else:
            print("Nu s-au găsit date.")