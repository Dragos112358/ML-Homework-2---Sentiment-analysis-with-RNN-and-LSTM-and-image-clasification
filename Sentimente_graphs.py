# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
import os
import re

# ==========================================
# 1. CONFIGURARE & ÎNCĂRCARE
# ==========================================
OUTPUT_DIR = "poze/sentimente"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Setări vizuale
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def load_data():
    if os.path.exists('train.csv') and os.path.exists('test.csv'):
        df_train = pd.read_csv('train.csv')
        df_test = pd.read_csv('test.csv')

        # Standardizare nume coloane
        if 'text' not in df_train.columns:
            df_train.rename(columns={df_train.columns[1]: 'text', df_train.columns[2]: 'label'}, inplace=True)
            df_test.rename(columns={df_test.columns[1]: 'text', df_test.columns[2]: 'label'}, inplace=True)

        # Eliminare valori nule
        df_train.dropna(subset=['text', 'label'], inplace=True)
        df_test.dropna(subset=['text', 'label'], inplace=True)

        return df_train, df_test
    else:
        print("❌ Nu am găsit fișierele csv!")
        return None, None


df_train, df_test = load_data()

if df_train is not None:
    print(f"✅ Date încărcate. Train: {len(df_train)}, Test: {len(df_test)}")

    # Combinăm pentru anumite analize globale, dar păstrăm distincția
    df_train['set'] = 'Train'
    df_test['set'] = 'Test'
    df_all = pd.concat([df_train, df_test])

    # ==========================================
    # 2. ANALIZA ECHILIBRULUI DE CLASE
    # ==========================================
    print("📊 Generare grafice echilibru clase...")

    # Grafic 1: Comparatie Train vs Test pe clase
    plt.figure(figsize=(10, 6))
    ax = sns.countplot(data=df_all, x='set', hue='label', palette='viridis')
    plt.title("Distribuția Claselor în Seturile de Train și Test")
    plt.xlabel("Set de Date")
    plt.ylabel("Număr de Exemple")
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 10), textcoords='offset points')
    plt.savefig(f"{OUTPUT_DIR}/1_class_balance_train_vs_test.png")
    plt.close()

    # Grafic 2: Pie Chart pentru Train (Procentual)
    plt.figure(figsize=(8, 8))
    counts = df_train['label'].value_counts()
    plt.pie(counts, labels=[f'Clasa {k}' for k in counts.index], autopct='%1.1f%%',
            colors=sns.color_palette('pastel'), startangle=90)
    plt.title("Proporția Claselor în Setul de Antrenare")
    plt.savefig(f"{OUTPUT_DIR}/2_pie_chart_train.png")
    plt.close()

    # ==========================================
    # 3. STATISTICI DESPRE TEXT (LUNGIME)
    # ==========================================
    print("📏 Generare statistici lungime text...")

    # Calculăm lungimile
    df_train['word_count'] = df_train['text'].apply(lambda x: len(str(x).split()))
    df_train['char_count'] = df_train['text'].apply(lambda x: len(str(x)))

    # Grafic 3: Histograma Numărului de Cuvinte per Clasă
    plt.figure(figsize=(12, 6))
    sns.histplot(data=df_train, x='word_count', hue='label', kde=True, bins=50, palette='coolwarm')
    plt.title("Distribuția Numărului de Cuvinte per Clasă")
    plt.xlim(0, 300)  # Limităm la 300 pentru vizibilitate (eliminăm outliers extremi)
    plt.xlabel("Număr de cuvinte")
    plt.savefig(f"{OUTPUT_DIR}/3_word_count_hist.png")
    plt.close()

    # Grafic 4: Boxplot Lungime Cuvinte (Detectare Outliers)
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df_train, x='label', y='word_count', palette='Set2')
    plt.title("Boxplot: Lungimea Textelor (Cuvinte) vs Etichetă")
    plt.ylim(0, 400)
    plt.savefig(f"{OUTPUT_DIR}/4_word_count_boxplot.png")
    plt.close()

    # Grafic 5: KDE Plot (Densitate) - Caractere
    plt.figure(figsize=(12, 6))
    sns.kdeplot(data=df_train, x='char_count', hue='label', fill=True, palette='husl')
    plt.title("Densitatea Lungimii Textelor (Număr Caractere)")
    plt.xlim(0, 2000)
    plt.savefig(f"{OUTPUT_DIR}/5_char_count_kde.png")
    plt.close()

    # ==========================================
    # 4. ANALIZA LEXICALĂ (FRECVENȚĂ CUVINTE)
    # ==========================================
    print("🔤 Generare analiză lexicală (poate dura puțin)...")

    # Stopwords Română (Hardcoded pentru a nu depinde de download-uri externe)
    STOPWORDS_RO = set([
        'de', 'la', 'și', 'si', 'în', 'in', 'cu', 'o', 'un', 'care', 'pe', 'să', 'sa',
        'se', 'el', 'ea', 'pentru', 'că', 'ca', 'este', 'sunt', 'am', 'ați', 'ati',
        'nu', 'mai', 'fi', 'din', 'ale', 'au', 'al', 'lui', 'le', 'a', 'm', 'ai', 'noi', 'voi'
    ])


    def get_top_n_words(corpus, n=20, ngram_range=(1, 1)):
        vec = CountVectorizer(stop_words=list(STOPWORDS_RO), ngram_range=ngram_range).fit(corpus)
        bag_of_words = vec.transform(corpus)
        sum_words = bag_of_words.sum(axis=0)
        words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
        words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)
        return words_freq[:n]


    # Separăm textele
    text_neg = df_train[df_train['label'] == 0]['text'].astype(str)
    text_pos = df_train[df_train['label'] == 1]['text'].astype(str)

    # Grafic 6: Top 20 Cuvinte - Clasa Negativă (0)
    common_words_neg = get_top_n_words(text_neg, 20)
    df_temp = pd.DataFrame(common_words_neg, columns=['ReviewText', 'count'])
    plt.figure(figsize=(12, 8))
    sns.barplot(data=df_temp, y='ReviewText', x='count', palette='Reds_d')
    plt.title("Top 20 Cele mai Frecvente Cuvinte - Recenzii NEGATIVE")
    plt.savefig(f"{OUTPUT_DIR}/6_top_words_negative.png")
    plt.close()

    # Grafic 7: Top 20 Cuvinte - Clasa Pozitivă (1)
    common_words_pos = get_top_n_words(text_pos, 20)
    df_temp = pd.DataFrame(common_words_pos, columns=['ReviewText', 'count'])
    plt.figure(figsize=(12, 8))
    sns.barplot(data=df_temp, y='ReviewText', x='count', palette='Greens_d')
    plt.title("Top 20 Cele mai Frecvente Cuvinte - Recenzii POZITIVE")
    plt.savefig(f"{OUTPUT_DIR}/7_top_words_positive.png")
    plt.close()

    # Grafic 8: Top 15 BIGRAME (Perechi de cuvinte) - Negativ
    common_bigrams_neg = get_top_n_words(text_neg, 15, ngram_range=(2, 2))
    df_temp = pd.DataFrame(common_bigrams_neg, columns=['ReviewText', 'count'])
    plt.figure(figsize=(12, 8))
    sns.barplot(data=df_temp, y='ReviewText', x='count', palette='magma')
    plt.title("Top 15 Bigrame (Expresii) - Recenzii NEGATIVE")
    plt.savefig(f"{OUTPUT_DIR}/8_top_bigrams_negative.png")
    plt.close()

    # Grafic 9: Top 15 BIGRAME (Perechi de cuvinte) - Pozitiv
    common_bigrams_pos = get_top_n_words(text_pos, 15, ngram_range=(2, 2))
    df_temp = pd.DataFrame(common_bigrams_pos, columns=['ReviewText', 'count'])
    plt.figure(figsize=(12, 8))
    sns.barplot(data=df_temp, y='ReviewText', x='count', palette='viridis')
    plt.title("Top 15 Bigrame (Expresii) - Recenzii POZITIVE")
    plt.savefig(f"{OUTPUT_DIR}/9_top_bigrams_positive.png")
    plt.close()

    # ==========================================
    # 5. WORD CLOUDS
    # ==========================================
    print("☁️ Generare WordClouds...")


    def generate_wordcloud(text_data, title, filename, colormap):
        all_text = " ".join(t for t in text_data)
        # Eliminare caractere speciale simple pentru wordcloud curat
        all_text = re.sub(r'[^a-zA-ZăâîșțĂÂÎȘȚ\s]', '', all_text).lower()

        wc = WordCloud(width=1600, height=800, max_words=200,
                       background_color='white', colormap=colormap,
                       stopwords=STOPWORDS_RO).generate(all_text)

        plt.figure(figsize=(16, 8))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=20)
        plt.savefig(f"{OUTPUT_DIR}/{filename}")
        plt.close()


    # Grafic 10: WordCloud Negativ
    generate_wordcloud(text_neg, "WordCloud - Recenzii Negative", "10_wordcloud_neg.png", "Reds")

    # Grafic 11: WordCloud Pozitiv
    generate_wordcloud(text_pos, "WordCloud - Recenzii Pozitive", "11_wordcloud_pos.png", "Greens")

    # Grafic 12: Scatter Text Length vs Sentiment (Jittered)
    plt.figure(figsize=(12, 6))
    sns.stripplot(data=df_train, x='label', y='word_count', palette='Set1', alpha=0.3, jitter=0.2)
    plt.title("Distribuția Lungimii Textului (Scatter Plot)")
    plt.ylim(0, 400)
    plt.savefig(f"{OUTPUT_DIR}/12_scatter_length.png")
    plt.close()

    print(f"\n🎉 Gata! 12 grafice au fost salvate în folderul '{OUTPUT_DIR}'")
else:
    print("❌ Nu s-au putut genera graficele.")