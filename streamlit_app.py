
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")

DATA_SAMPLE = "output/cleaned_sample.csv"
st.title("CORD-19 Data Explorer")
st.write("Simple interactive exploration of the CORD-19 metadata (titles, years, journals).")

# Load data (safe)
@st.cache_data
def load_data(path):
    if not os.path.exists(path):
        st.error(f"Data file not found: {path}. Run analysis.py first to generate a sample.")
        return None
    return pd.read_csv(path)

df = load_data(DATA_SAMPLE)
if df is None:
    st.stop()

# Basic overview
st.sidebar.header("Controls")
min_year = int(df['year'].min()) if 'year' in df.columns and df['year'].notnull().any() else 2019
max_year = int(df['year'].max()) if 'year' in df.columns and df['year'].notnull().any() else 2022
year_range = st.sidebar.slider("Select year range", min_year, max_year, (min_year, max_year))

# Filter by year
if 'year' in df.columns:
    df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

st.sidebar.write(f"Showing {len(df)} records in selected range.")

# Show top journals
journal_col = [c for c in df.columns if 'journal' in c.lower()]
if journal_col:
    jc = journal_col[0]
else:
    jc = None

col1, col2 = st.columns([2,1])

with col1:
    st.subheader("Publications by Year")
    if 'year' in df.columns:
        counts = df['year'].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8,3))
        sns.barplot(x=counts.index.astype(int), y=counts.values, ax=ax)
        ax.set_xlabel("Year")
        ax.set_ylabel("Number of Publications")
        st.pyplot(fig)
    else:
        st.info("No year data available in sample.")

    st.subheader("Top Journals")
    if jc:
        jt = df[jc].fillna("Unknown")
        top = jt.value_counts().head(15)
        fig2, ax2 = plt.subplots(figsize=(6,6))
        sns.barplot(y=top.index, x=top.values, ax=ax2)
        ax2.set_xlabel("Count")
        ax2.set_ylabel("Journal")
        st.pyplot(fig2)
    else:
        st.info("Journal column not found.")

with col2:
    st.subheader("Wordcloud of Titles")
    if 'title' in df.columns:
        titles = df['title'].dropna().astype(str).head(1000)  # limit for speed
        text = " ".join(titles.tolist())
        wc = WordCloud(width=600, height=400, background_color='white').generate(text)
        fig3, ax3 = plt.subplots(figsize=(6,4))
        ax3.imshow(wc, interpolation='bilinear')
        ax3.axis('off')
        st.pyplot(fig3)
    else:
        st.info("Title column not found in sample.")

# Show sample table with filters
st.subheader("Sample of Data")
# Dynamically pick default columns that exist
possible_defaults = ['title', 'year', 'published_date']  # adjust as needed
default_cols = [c for c in possible_defaults if c in df.columns]

show_cols = st.multiselect(
    "Columns to show",
    options=df.columns.tolist(),
    default=default_cols if default_cols else df.columns.tolist()[:3]
)
