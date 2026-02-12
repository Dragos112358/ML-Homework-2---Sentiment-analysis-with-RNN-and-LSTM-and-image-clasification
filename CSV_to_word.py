import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

# ==========================================
# CONFIGURARE
# ==========================================
# Pune aici numele fișierului tău CSV generat anterior
#NUME_FISIER_CSV = "Rezultate_CSV/rezultate_MLP_Land_Scratch.csv"
#NUME_FISIER_CSV = "Rezultate_CSV/rezultate_MLP_Land_FineTune.csv"
NUME_FISIER_CSV = "Rezultate_CSV/rezultate_CNN_Land_FineTune.csv"

NUME_FISIER_WORD = "Tabel_Rezultate_Formatat.docx"


def convert_csv_to_word(csv_path, docx_path):
    if not os.path.exists(csv_path):
        print(f"❌ Eroare: Nu găsesc fișierul {csv_path}")
        return

    print(f"📖 Citesc fișierul: {csv_path}")

    # 1. Încărcare și Procesare Date
    df = pd.read_csv(csv_path)

    # Rotunjim doar coloanele numerice la 4 zecimale
    numeric_cols = df.select_dtypes(include=['float', 'float64']).columns
    df[numeric_cols] = df[numeric_cols].round(4)

    # Dacă coloana epoch e float (1.0), o facem int (1)
    if 'epoch' in df.columns:
        df['epoch'] = df['epoch'].astype(int)

    # Opțional: Renunțăm la coloanele 'model' și 'augment' dacă vrei tabelul mai aerisit
    # df = df.drop(columns=['model', 'augment'], errors='ignore')

    # 2. Creare Document Word
    doc = Document()

    # --- Setare Pagină pe Landscape (Orizontală) ---
    # Este vital pentru că tabelul e lat
    section = doc.sections[0]
    new_width, new_height = section.page_height, section.page_width
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = new_width
    section.page_height = new_height

    # Titlu
    titlu = doc.add_heading(f'Rezultate: {csv_path}', 0)
    titlu.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 3. Creare Tabel
    # Adăugăm un tabel cu stil
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = 'Table Grid'  # Stil standard cu linii

    # --- Adăugare Header ---
    hdr_cells = table.rows[0].cells
    for i, column_name in enumerate(df.columns):
        # Facem numele coloanelor mai frumoase (ex: train_loss -> Train Loss)
        clean_name = column_name.replace('_', ' ').title()
        # Scurtăm numele lungi pentru a economisi spațiu
        clean_name = clean_name.replace("Precision", "Prec").replace("Recall", "Rec").replace("Accuracy", "Acc")

        paragraph = hdr_cells[i].paragraphs[0]
        runner = paragraph.add_run(clean_name)
        runner.bold = True
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # --- Adăugare Date ---
    print("✍️ Scriu datele în Word...")
    for index, row in df.iterrows():
        row_cells = table.add_row().cells
        for i, value in enumerate(row):
            cell = row_cells[i]
            # Convertim valoarea în string
            cell.text = str(value)
            # Aliniem la centru
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

            # Opțional: micșorăm fontul dacă tabelul e uriaș
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9)

    # 4. Salvare
    doc.save(docx_path)
    print(f"✅ Gata! Document salvat: {docx_path}")


if __name__ == "__main__":
    # Poți rula funcția pentru fiecare CSV generat de tine

    # Exemplu pentru un singur fișier (modifică numele sus la CONFIGURARE)
    convert_csv_to_word(NUME_FISIER_CSV, NUME_FISIER_WORD)

    # SAU, dacă vrei să convertești TOATE csv-urile din folder automat:
    # import glob
    # for fisier in glob.glob("*.csv"):
    #     nume_word = fisier.replace(".csv", ".docx")
    #     convert_csv_to_word(fisier, nume_word)