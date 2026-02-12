import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. CONFIGURARE - ÎNCARCĂ FIȘIERELE TALE AICI
# ==========================================

# CAZUL A: Ai două fișiere CSV separate (recomandat pentru claritate)
# Înlocuiește cu numele fișierelor tale reale
file_no_aug = 'CSV_land_patches/rezultate_cnn_fara_augmentari.csv'  # ex: experimentul baseline
file_aug = 'CSV_land_patches/rezultate_cnn_cu_augmentari.csv'  # ex: experimentul cu albumentations

try:
    # Încărcăm datele
    df_no_aug = pd.read_csv(file_no_aug)
    df_aug = pd.read_csv(file_aug)

    # Adăugăm o etichetă pentru legendă dacă nu există în coloana 'Model'
    df_no_aug['Experiment'] = 'Fără Augmentări'
    df_aug['Experiment'] = 'Cu Augmentări'

    # Le unim într-un singur DataFrame pentru plotare
    df_final = pd.concat([df_no_aug, df_aug], ignore_index=True)

except FileNotFoundError:
    print("⚠️ Nu am găsit fișierele CSV specifice. Verifică numele lor în secțiunea 1.")
    # CAZUL B: Ai un singur fișier cu toate datele
    # df_final = pd.read_csv('toate_rezultatele.csv')
    # df_final['Experiment'] = df_final['Model'] # Folosim coloana Model pentru legendă

    # Generăm date dummy doar ca să nu crape scriptul dacă îl rulezi fără fișiere
    print("generând date dummy pentru demo...")
    df_final = pd.DataFrame({
        'Epoch': list(range(1, 16)) * 2,
        'Val_Acc': [0.6 + i * 0.01 for i in range(15)] + [0.65 + i * 0.015 for i in range(15)],
        'Val_Loss': [1.5 - i * 0.05 for i in range(15)] + [1.4 - i * 0.06 for i in range(15)],
        'Experiment': ['Fără Augmentări'] * 15 + ['Cu Augmentări'] * 15
    })

# ==========================================
# 2. GENERARE GRAFICE COMPARATIVE
# ==========================================

# Setări estetice (Seaborn)
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

# Creăm o figură cu 2 grafice (Loss și Accuracy)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# --- GRAFIC 1: VALIDATION LOSS (Comparativ) ---
# Tema cere curbele de loss. Loss-ul pe Validare este cel mai important pentru a judeca performanța.
sns.lineplot(data=df_final, x='Epoch', y='Val_Loss', hue='Experiment', style='Experiment',
             markers=True, dashes=False, linewidth=2.5, ax=ax1, palette="viridis")

ax1.set_title('Comparație Loss (Validare)', fontweight='bold', pad=15)
ax1.set_xlabel('Epoca')
ax1.set_ylabel('Loss')
ax1.legend(title='Configurație')
ax1.grid(True, linestyle='--', alpha=0.7)

# --- GRAFIC 2: VALIDATION ACCURACY (Comparativ) ---
sns.lineplot(data=df_final, x='Epoch', y='Val_Acc', hue='Experiment', style='Experiment',
             markers=True, dashes=False, linewidth=2.5, ax=ax2, palette="viridis")

ax2.set_title('Comparație Acuratețe (Validare)', fontweight='bold', pad=15)
ax2.set_xlabel('Epoca')
ax2.set_ylabel('Acuratețe')
# Formatăm axa Y să arate procente (opțional)
vals = ax2.get_yticks()
ax2.set_yticklabels(['{:,.0%}'.format(x) for x in vals])
ax2.legend(title='Configurație', loc='lower right')
ax2.grid(True, linestyle='--', alpha=0.7)

# Titlu general
plt.suptitle('Impactul Augmentării Datelor (Albumentations)', fontsize=16, y=1.05)

# Salvare și afișare
plt.tight_layout()
plt.savefig('comparatie_augmentari.png', dpi=300, bbox_inches='tight')
print("\n✅ Graficul a fost salvat ca 'comparatie_augmentari.png'")
plt.show()