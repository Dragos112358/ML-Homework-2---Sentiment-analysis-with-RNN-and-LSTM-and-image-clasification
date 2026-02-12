# -*- coding: utf-8 -*-
'''import os
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

# ==========================================
# CONFIGURARE
# ==========================================
SOURCE_FOLDER = "poze"
OUTPUT_FILENAME = "Raport.docx"
EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', s)]


def create_word_report():
    doc = Document()

    # ---------------------------------------------------------
    # MODIFICARE MAJORĂ: Forțăm stilul 'Normal' să fie curat
    # ---------------------------------------------------------
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    # Ne asigurăm că nu există borduri sau sublinieri ascunse
    font.underline = False

    # ==========================================
    # 1. TITLU PRINCIPAL (Size 40, Times New Roman, Normal)
    # ==========================================
    title_paragraph = doc.add_paragraph()
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Resetăm orice stil existent
    title_paragraph.style = doc.styles['Normal']

    title_run = title_paragraph.add_run('Raport Analiză Date și Grafice')
    title_run.bold = False
    title_run.font.name = 'Times New Roman'
    title_run.font.size = Pt(40)
    title_run.font.color.rgb = RGBColor(0, 0, 0)  # Negru pur
    title_run.underline = False  # Explicit FĂRĂ subliniere

    title_paragraph.paragraph_format.space_after = Pt(24)

    print(f"🔍 Caut imagini în folderul '{SOURCE_FOLDER}'...")

    # 2. Colectare imagini
    found_images = []
    for root, dirs, files in os.walk(SOURCE_FOLDER):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                full_path = os.path.join(root, file)
                found_images.append(full_path)

    if not found_images:
        print("❌ Nu s-au găsit imagini!")
        return

    # 3. Sortare
    found_images.sort(key=natural_sort_key)

    print(f"✅ Am găsit {len(found_images)} imagini. Generare document...")

    # 4. Adăugare conținut
    for img_path in found_images:
        try:
            filename = os.path.basename(img_path)
            clean_name = os.path.splitext(filename)[0].replace("_", " ")

            # ==========================================
            # 2. SUBTITLU POZĂ (Size 20, Times New Roman, Normal)
            # ==========================================
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.style = doc.styles['Normal']  # Resetare stil

            runner = p.add_run(clean_name)
            runner.bold = False
            runner.font.name = 'Times New Roman'
            runner.font.size = Pt(20)
            runner.font.color.rgb = RGBColor(0, 0, 0)
            runner.underline = False  # Explicit FĂRĂ subliniere

            # ==========================================
            # 3. IMAGINEA
            # ==========================================
            doc.add_picture(img_path, width=Inches(6))

            last_paragraph = doc.paragraphs[-1]
            last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.add_paragraph("\n")

            print(f"   -> Adăugat: {clean_name}")

        except Exception as e:
            print(f"⚠️ Eroare la {img_path}: {e}")

    doc.save(OUTPUT_FILENAME)
    print(f"\n🎉 Gata! Document salvat: '{OUTPUT_FILENAME}'")


if __name__ == "__main__":
    if os.path.exists(SOURCE_FOLDER):
        create_word_report()
    else:
        print(f"❌ Eroare: Folderul '{SOURCE_FOLDER}' nu există.")'''

import os
from docx import Document
from docx.shared import Inches

# ================= CONFIGURARE =================
DOC_NAME = "Raport_Grafice_Complet.docx"
# Salvăm sub alt nume pentru siguranță, poți redenumi manual după verificare
OUTPUT_NAME = "Raport_Grafice_Complet.docx"

# Textul pe care trebuie să îl scrii tu în Word la pagina 25
PLACEHOLDER = "[[AICI_GRAFICE]]"

PATHS = {
    "Analiza Sentimentelor (RNN vs LSTM)": os.path.join("Poze", "Grafice_Sentimente"),
    "Recunoaștere Imagini (ImageBits)": os.path.join("Poze", "Grafice_image_recognition"),
}


def insert_images_at_placeholder():
    # 1. Verificăm existența documentului
    if not os.path.exists(DOC_NAME):
        print(f"❌ Eroare: Nu găsesc fișierul '{DOC_NAME}'.")
        print(f"⚠️ Te rog asigură-te că ai scris {PLACEHOLDER} în el la pagina 25!")
        return

    print(f"📖 Deschid documentul '{DOC_NAME}'...")
    doc = Document(DOC_NAME)

    # 2. Căutăm paragraful care conține semnul [[AICI_GRAFICE]]
    target_paragraph = None
    for p in doc.paragraphs:
        if PLACEHOLDER in p.text:
            target_paragraph = p
            break

    if target_paragraph is None:
        print(f"❌ EROARE: Nu am găsit textul '{PLACEHOLDER}' în document!")
        print("👉 Te rog deschide Word-ul, mergi la pagina 25 și scrie: [[AICI_GRAFICE]]")
        print("   Apoi salvează, închide Word-ul și rulează scriptul din nou.")
        return
    else:
        print(f"✅ Am găsit marcajul '{PLACEHOLDER}'. Încep inserarea graficelor acolo...")
        # Ștergem textul placeholder-ului ca să nu rămână în document
        target_paragraph.text = ""

    # Funcție ajutătoare care inserează ÎNAINTE de paragraful țintă
    # Astfel, ordinea se păstrează, iar ținta este împinsă mereu mai jos
    def insert_image_batch(title_section, path_folder, filter_keyword=None):
        if not os.path.exists(path_folder):
            return

        # Inserăm un titlu de secțiune
        p_title = target_paragraph.insert_paragraph_before(title_section)
        p_title.style = 'Heading 2'

        images = sorted([f for f in os.listdir(path_folder) if f.endswith('.png')])

        # Filtrare suplimentară (pt LandPatches/ImageBits care sunt în același folder)
        if filter_keyword:
            images = [f for f in images if filter_keyword in f]

        for img_name in images:
            full_path = os.path.join(path_folder, img_name)
            print(f"   ➕ Adaug: {img_name}")

            # 1. Adăugăm titlul pozei (Caption)
            clean_name = img_name.replace(".png", "").replace("_", " ")
            p_cap = target_paragraph.insert_paragraph_before(clean_name)
            p_cap.style = 'Caption'

            # 2. Adăugăm poza
            # Truc: Creăm un paragraf nou înainte de target, apoi adăugăm un "run" cu poza
            p_img = target_paragraph.insert_paragraph_before()
            run = p_img.add_run()
            run.add_picture(full_path, width=Inches(6.0))

            # 3. Spațiu gol
            target_paragraph.insert_paragraph_before("")

    # ================= PROCESAREA EFECTIVĂ =================

    # 1. Sentimente
    insert_image_batch(
        "1. Analiza Sentimentelor",
        PATHS["Analiza Sentimentelor (RNN vs LSTM)"]
    )

    # Adăugăm un Page Break după secțiune (opțional, dar arată mai bine)
    # E complicat de inserat page break "before", așa că inserăm doar spațiu mare
    target_paragraph.insert_paragraph_before("\n")

    # 2. ImageBits
    insert_image_batch(
        "2. Recunoaștere Imagini - Dataset ImageBits",
        PATHS["Recunoaștere Imagini (ImageBits)"],
        filter_keyword="ImageBits"
    )

    target_paragraph.insert_paragraph_before("\n")

    # 3. LandPatches
    insert_image_batch(
        "3. Recunoaștere Imagini - Dataset LandPatches",
        PATHS["Recunoaștere Imagini (ImageBits)"],  # Același folder sursă
        filter_keyword="LandPatches"
    )

    # 4. Salvare
    doc.save(OUTPUT_NAME)
    print(f"\n✅ Gata! Documentul actualizat este: '{OUTPUT_NAME}'")


if __name__ == "__main__":
    insert_images_at_placeholder()