# NLP Homework 1: Corpus Analysis

**Course:** Natural Language Processing  
**Semester:** Winter 2026

---

## Project Overview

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

## Repository Structure

```
NLP-Homework-01-Corpus-Analysis/
│
├── README.md                          # This file
├── Report.md                          # Detailed analysis report
│
├── Code/                             
│   ├── README.md                      # Implementation documentation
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

## Quick Start

### 1. Run the Analysis
- Open `Code/HW1_Corpus_Analysis.ipynb` in Google Colab
- The notebook installs all dependencies at the top with `!pip install`
- Run all cells sequentially (takes about 10-15 minutes)
- The notebook will:
  - Download 15 books from Project Gutenberg
  - Preprocess 571 chapters into bag-of-words format
  - Compute log-likelihood ratios for distinctive words
  - Train LDA topic model with k=10 topics
  - Export results to CSV files

### 2. View Results
- Check the `Results/` folder for CSV outputs and visualizations
- Read `Report.md` for complete analysis and findings

---

## Dataset

- **Source:** Project Gutenberg (public domain books)
- **Total Books:** 15 (5 per genre)
- **Total Documents:** 571 chapters
  - Romance: 221 documents (avg 2,551 words)
  - Science Fiction/Fantasy: 115 documents (avg 2,679 words)
  - Mystery: 235 documents (avg 1,540 words)

See `Dataset/README.md` for the complete book list and details.

---

## Technologies Used

- **Python 3.x**
- **NLTK** - Tokenization, stopword removal, lemmatization
- **scikit-learn** - Bag-of-words vectorization and LDA topic modeling
- **Pandas** - Data manipulation
- **Matplotlib** - Visualizations
- **NumPy** - Numerical operations
- **SciPy** - Sparse matrix operations

All dependencies are installed directly in the notebook with `!pip install`.

---

## Key Findings

### Distinctive Words (Naïve Bayes Log-Likelihood Ratios)

Character names dominate all three genres - I was surprised by this, but it makes sense for character-driven classic literature:

**Mystery:** holmes (8.33), sherlock (6.56), watson (6.28)
- Sherlock Holmes stories focus heavily on recurring characters
- Detective vocabulary is there but secondary to character names

**Romance:** emma (6.83), elinor (6.64), marianne (6.44), darcy (6.17)
- Each name corresponds to a different Jane Austen novel
- Shows how character relationships drive these narratives

**Science Fiction/Fantasy:** fogg (7.49), passepartout (7.06), nemo (7.00)
- Mix of character names and adventure vocabulary (submarine, captain, sea)
- Reflects exploration and journey themes

### Topic Modeling (LDA with k=10 topics)

The LDA model did a really good job discovering topics that align with individual books, not just genres:

**Book-specific topics I identified:**
- Pride & Prejudice (elizabeth, darcy, bennet)
- Emma (emma, elton, weston)
- Sense & Sensibility (elinor, marianne)
- Sherlock Holmes (holmes, watson, sir)
- Jules Verne sea adventures (nemo, fogg, captain, sea)
- The Invisible Man - split into both mystery and sci-fi topics!

**Genre clustering:**
- Mystery: 93.5% dominated by Sherlock Holmes topic (super clean clustering)
- Romance: 50% Sense & Sensibility + 35% Female Characters
- Sci-Fi: 67% Sea Adventure (makes sense - 3 of 5 books are Jules Verne sea stories)

### Experimental Results

**Lemmatization:** Minimal impact on this corpus
- Character names (the most distinctive features) don't benefit from lemmatization
- Not worth the extra processing time

**Binary vs Count BOW:** Count-based gave more interpretable results
- Binary emphasized vocabulary diversity over importance
- Count-based better captured central characters who get mentioned repeatedly

**Critical finding:** Stopword removal was the single most important preprocessing step. Without it, topics were dominated by "the", "and", "was" and were completely useless.

---

## Report

The complete analysis report is in `Report.md`.

**Report includes:**
1. **Dataset Description** - Why I chose these books, data collection, document splitting
2. **Methodology** - Preprocessing decisions, formulas, parameter choices
3. **Results & Analysis** - Tables and visualizations with interpretations
4. **Discussion** - Insights discovered and personal lessons learned

---

## Assignment Requirements

This project fulfills all requirements for NLP Homework 1:

✅ **Dataset Collection** - 571 documents across 3 categories (well above 100 minimum)  
✅ **Bag-of-Words Conversion** - Count-based, TF-IDF, and binary representations  
✅ **Naïve Bayes Analysis** - Computed probabilities with add-one smoothing, identified top 10 distinctive words per genre  
✅ **Topic Modeling** - Ran LDA with k=10 topics, labeled topics, analyzed topic-genre relationships  
✅ **Experimentation** - Tested lemmatization and binary BOW variations  

---

## Contact

**Chaima Zaghouani**  
Email: chaimaza@umich.edu  
GitHub: [@Chaima-Zaghouani](https://github.com/Chaima-Zaghouani)

---

## License & Copyright

This project is for educational purposes as part of the NLP course at UM-Flint, Winter 2026.

All literary texts are in the public domain via Project Gutenberg (published before 1928).
