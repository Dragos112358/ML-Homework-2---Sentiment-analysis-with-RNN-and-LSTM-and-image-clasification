import docx
import os


def extrage_text_docx(cale_fisier):
    """
    Extrage tot textul dintr-un fișier .docx (paragrafe și tabele).
    Nu modifică fișierul original.
    """
    # Verificăm dacă fișierul există
    if not os.path.exists(cale_fisier):
        return "Eroare: Fișierul nu a fost găsit."

    try:
        # Încărcăm documentul în memorie (doar citire)
        doc = docx.Document(cale_fisier)

        text_complet = []

        # 1. Extragem textul din paragrafele normale
        for para in doc.paragraphs:
            if para.text.strip():  # Ignorăm liniile goale, dacă dorești
                text_complet.append(para.text)

        # 2. Extragem textul din tabele (dacă există)
        for tabel in doc.tables:
            for rand in tabel.rows:
                for celula in rand.cells:
                    # Celulele pot conține mai multe paragrafe
                    for para in celula.paragraphs:
                        if para.text.strip():
                            text_complet.append(para.text)

        # Returnăm tot textul unit prin linie nouă
        return '\n'.join(text_complet)

    except Exception as e:
        return f"A apărut o eroare la citirea fișierului: {e}"


# --- Exemplu de utilizare ---
if __name__ == "__main__":
    # Înlocuiește 'documentul_tau.docx' cu numele real al fișierului
    nume_fisier = 'Raport_Grafice_Complet.docx'

    rezultat = extrage_text_docx(nume_fisier)

    # Afișăm textul în consolă
    print("-" * 30)
    print("TEXT EXTRAS:")
    print("-" * 30)
    print(rezultat)

    # Opțional: Putem salva textul extras într-un fișier .txt separat
    # (Fișierul Word original rămâne neatins)
    with open('text_extras.txt', 'w', encoding='utf-8') as f:
        f.write(rezultat)
    print("\nTextul a fost salvat și în 'text_extras.txt'")