

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import nltk
import string

# ensure nltk resources 
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

DATA_PATH = "data/metadata.csv"
OUTPUT_DIR = "output"
SAMPLE_NROWS = None  # set to an int like 20000 if you want to use a subset

os.makedirs(OUTPUT_DIR, exist_ok=True)

def safe_read_csv(path, nrows=None):
    """Read CSV with error handling; allow sampling via nrows."""
    try:
        df = pd.read_csv(path, nrows=nrows, low_memory=False)
        return df
    except FileNotFoundError:
        raise SystemExit(f"File not found: {path}. Place metadata.csv in the data/ folder.")
    except Exception as e:
        raise SystemExit(f"Failed to read CSV: {e}")

def main():
    print("Loading data...")
    df = safe_read_csv(DATA_PATH, nrows=SAMPLE_NROWS)
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns.")

    # Basic exploration
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values (top columns):")
    print(df.isnull().sum().sort_values(ascending=False).head(20))

    # Convert publish_time to datetime where possible
    if 'publish_time' in df.columns:
        df['publish_time_parsed'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time_parsed'].dt.year
        print("\nYear value counts (top):")
        print(df['year'].value_counts().sort_index().head(20))
    else:
        print("No publish_time column found in metadata.")

    # Create an abstract word count column if abstract exists
    if 'abstract' in df.columns:
        df['abstract_word_count'] = df['abstract'].fillna("").astype(str).apply(lambda s: len(s.split()))
        print("\nAbstract word count stats:")
        print(df['abstract_word_count'].describe())
    else:
        print("No abstract column.")

    # Cleaned dataset: drop rows missing title and paper_id (if present)
    required_cols = []
    if 'title' in df.columns:
        required_cols.append('title')
    if 'paper_id' in df.columns:
        required_cols.append('paper_id')

    cleaned = df.dropna(subset=required_cols) if required_cols else df.copy()
    print(f"\nAfter dropping rows missing required columns, rows = {len(cleaned)}")

    # Analysis: count papers by year
    if 'year' in cleaned.columns:
        year_counts = cleaned['year'].value_counts().sort_index()
        plt.figure(figsize=(8,4))
        sns.barplot(x=year_counts.index.astype('Int64'), y=year_counts.values)
        plt.title("Publications by Year")
        plt.xlabel("Year")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'publications_by_year.png'))
        plt.close()
        print(f"Saved publications_by_year.png to {OUTPUT_DIR}")

    # Top journals by number of papers
    # metadata may use 'journal' or 'journal' fields like 'journal' or 'journal_name'
    journal_cols = [c for c in cleaned.columns if 'journal' in c.lower()]
    if journal_cols:
        jc = journal_cols[0]
        top_journals = cleaned[jc].fillna("Unknown").value_counts().head(20)
        plt.figure(figsize=(10,6))
        sns.barplot(y=top_journals.index, x=top_journals.values)
        plt.title(f"Top Journals ({jc})")
        plt.xlabel("Count")
        plt.ylabel("Journal")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'top_journals.png'))
        plt.close()
        print(f"Saved top_journals.png to {OUTPUT_DIR}")
    else:
        print("No journal-like column found (skipping top journals).")

    # Word frequency in titles - simple processing
    if 'title' in cleaned.columns:
        print("Computing word frequencies for titles (simple tokenization)...")
        titles = cleaned['title'].dropna().astype(str).tolist()
        tokens = []
        for t in titles:
            # basic tokenization: lowercase, remove punctuation
            t = t.lower()
            t = t.translate(str.maketrans('', '', string.punctuation))
            tokens.extend(nltk.word_tokenize(t))
        # remove stopwords (use NLTK english stopwords)
        try:
            stopwords = set(nltk.corpus.stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            stopwords = set(nltk.corpus.stopwords.words('english'))

        filtered = [w for w in tokens if w.isalpha() and w not in stopwords and len(w) > 2]
        freq = Counter(filtered)
        most_common = freq.most_common(50)
        print("Top 20 title words:", most_common[:20])

        # Create a wordcloud
        wc = WordCloud(width=1200, height=600, background_color='white').generate_from_frequencies(freq)
        plt.figure(figsize=(12,6))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'titles_wordcloud.png'))
        plt.close()
        print(f"Saved titles_wordcloud.png to {OUTPUT_DIR}")
    else:
        print("No title column found.")

    # Save cleaned sample to CSV for downstream app
    cleaned_sample_path = os.path.join(OUTPUT_DIR, 'cleaned_sample.csv')
    cleaned.head(2000).to_csv(cleaned_sample_path, index=False)
    print(f"Saved cleaned sample to {cleaned_sample_path}")

    print("Analysis complete.")

if __name__ == "__main__":
    main()
