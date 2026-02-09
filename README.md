# NLP Homework 1: Corpus Analysis

**Course:** Natural Language Processing  
**Semester:** Winter 2026  


---

## 📚 Project Overview

This project analyzes classic literature from Project Gutenberg to discover linguistic patterns that distinguish three genres: Romance, Science Fiction/Fantasy, and Mystery. Using bag-of-words analysis, Naïve Bayes, and topic modeling, I found clear vocabulary signatures for each genre and discovered that the same author's different books have distinct computational fingerprints.

**Dataset:**
- **Romance** - 5 Jane Austen novels
- **Science Fiction/Fantasy** - 5 books by H.G. Wells and Jules Verne
- **Mystery** - 5 Sherlock Holmes stories by Arthur Conan Doyle

**Analysis Methods:**
1. Text preprocessing and bag-of-words conversion
2. Naïve Bayes log-likelihood ratio analysis to find distinctive words
3. Topic modeling using Latent Dirichlet Allocation (LDA)
4. Experimentation with different preprocessing techniques

---

## 📁 Repository Structure

```
NLP-Homework-01-Corpus-Analysis/
│
├── README.md                          # This file
├── Report.md                          # Detailed analysis report
├── Report.pdf                         # Final report (PDF version)
│
├── Code/                             
│   ├── README.md                      # Implementation documentation
│   ├── requirements.txt               # Python dependencies
│   └── HW1_Corpus_Analysis.ipynb      # Main analysis notebook
│
├── Dataset/
│   ├── README.md                      # Dataset description
│   └── books_metadata.csv             # Information about the 15 books
│
└── Results/
    ├── README.md                      # Results summary
    ├── dataset_statistics.csv         # Corpus statistics by genre
    ├── llr_top_words_by_genre.csv     # Distinctive words analysis
    ├── topic_modeling_results.csv     # LDA topics with labels
    ├── genre_topic_distribution.csv   # Topic-genre relationships
    └── figures/                       # Visualizations
        ├── documents_and_words_by_genre.png
        └── topic_distribution_by_genre.png
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r Code/requirements.txt
```

### 2. Run the Analysis
- Open `Code/HW1_Corpus_Analysis.ipynb` in Google Colab or Jupyter Notebook
- Run all cells sequentially (takes ~10-15 minutes)
- The notebook will:
  - Download 15 books from Project Gutenberg
  - Preprocess 571 chapters into bag-of-words format
  - Compute log-likelihood ratios for distinctive words
  - Train LDA topic model with k=10 topics
  - Export results to CSV files

### 3. View Results
- Check the `Results/` folder for CSV outputs and analysis
- View figures in `Results/figures/`
- Read `Report.pdf` for complete analysis and findings

---

## 📊 Dataset

- **Source:** Project Gutenberg (public domain books)
- **Total Books:** 15 (5 per genre)
- **Total Documents:** 571 chapters
  - Romance: 221 documents (avg 2,551 words)
  - Science Fiction/Fantasy: 115 documents (avg 2,679 words)
  - Mystery: 235 documents (avg 1,540 words)

See `Dataset/README.md` for complete book list and details.

---

## 🛠️ Technologies Used

- **Python 3.x** - Programming language
- **NLTK** - Tokenization, stopword removal, lemmatization
- **scikit-learn** - Bag-of-words vectorization and LDA topic modeling
- **Pandas** - Data manipulation and analysis
- **Matplotlib** - Data visualization
- **NumPy** - Numerical computing
- **SciPy** - Sparse matrix operations for efficient storage

---

## 📈 Key Findings

### Distinctive Words (Naïve Bayes Log-Likelihood Ratios)

Character names dominate all three genres - revealing the character-driven nature of classic literature:

**Mystery:** holmes (8.33), sherlock (6.56), watson (6.28)
- Sherlock Holmes stories are tightly focused on recurring characters
- Detective and investigation vocabulary present but secondary to names

**Romance:** emma (6.83), elinor (6.64), marianne (6.44), darcy (6.17)
- Each distinctive name corresponds to a different Jane Austen novel
- Character relationships are central to these narratives

**Science Fiction/Fantasy:** fogg (7.49), passepartout (7.06), nemo (7.00)
- Mix of character names and adventure vocabulary (submarine, captain, sea)
- Reflects exploration and journey themes

### Topic Modeling (LDA with k=10 topics)

The LDA model successfully discovered topics that align with individual books, not just genres:

**Book-specific topics identified:**
- Pride & Prejudice (elizabeth, darcy, bennet)
- Emma (emma, elton, weston)
- Sense & Sensibility (elinor, marianne)
- Sherlock Holmes (holmes, watson, sir)
- Jules Verne sea adventures (nemo, fogg, captain, sea)
- The Invisible Man - split into mystery and sci-fi topics!

**Genre clustering:**
- Mystery: 93.5% dominated by Sherlock Holmes topic (extremely clean)
- Romance: 50% Sense & Sensibility + 35% Female Characters
- Sci-Fi: 67% Sea Adventure (3 of 5 books are Jules Verne sea stories)

### Experimental Results

**Lemmatization:** Minimal impact on this corpus
- Character names (most distinctive features) don't benefit from lemmatization
- Not worth the extra processing time

**Binary vs Count BOW:** Count-based produced more interpretable results
- Binary emphasized vocabulary diversity over importance
- Count-based better captured central characters mentioned repeatedly

**Critical finding:** Stopword removal was the single most important preprocessing step - without it, topics were dominated by "the", "and", "was"

---

## 📄 Report

The complete analysis report is available as `Report.pdf` (converted from `Report.md`).

**Report includes:**
1. **Dataset Description** - Why I chose these books, data collection process, document splitting strategy
2. **Methodology** - Detailed preprocessing decisions, formulas used, parameter choices
3. **Results & Analysis** - Tables and visualizations with interpretations
4. **Discussion** - Literary insights discovered and personal lessons learned

---

## 📝 Assignment Requirements

This project fulfills all requirements for NLP Homework 1:

✅ **Dataset Collection** - 571 documents across 3 categories (well above 100 minimum)  
✅ **Bag-of-Words Conversion** - Count-based, TF-IDF, and binary representations  
✅ **Naïve Bayes Analysis** - Computed probabilities with add-one smoothing, identified top 10 distinctive words per genre  
✅ **Topic Modeling** - Ran LDA with k=10 topics, labeled topics, analyzed topic-genre relationships  
✅ **Experimentation** - Tested lemmatization and binary BOW variations  

---

## 🎓 What I Learned

**Technical insights:**
- Stopword removal is critical for topic modeling quality
- Manual inspection often beats automatic metrics (k=8 had best perplexity but k=10 was more interpretable)
- Not all preprocessing steps matter equally - lemmatization had minimal impact on this corpus

**About the data:**
- Classic literature is extremely character-driven - names dominate genre signatures
- LDA can distinguish individual books within the same genre and author
- The Invisible Man bridges mystery and science fiction genres

**Challenges:**
- Inconsistent chapter formatting across books required fallback splitting logic
- Some "chapters" ended up being entire books (outliers in word counts)
- Subjective topic labeling - different people might label topics differently

---

## 📧 Contact

**Chaima Zaghouani**  
Email: chaimaza@umich.edu  
GitHub: [@Chaima-Zaghouani](https://github.com/Chaima-Zaghouani)

Project Repository: https://github.com/Chaima-Zaghouani/NLP-Homework-01-Corpus-Analysis

---

## 📜 License & Copyright

This project is for educational purposes as part of the NLP course at UM-Flint, Winter 2026.

All literary texts are in the public domain via Project Gutenberg (published before 1928).
