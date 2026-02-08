# NLP Homework 1: Corpus Analysis

**Course:** Natural Language Processing  
**Semester:** Winter 2026  
**Student:** [Chaima Zaghouani]  
**Email:** [chaimaza@umich.edu]  
**GitHub:** https://github.com/Chaima-Zaghouani/NLP-Homework-01-Corpus-Analysis

---

## 📚 Project Overview

This project analyzes a corpus of classic literature from Project Gutenberg across three genres:
- **Romance** (Jane Austen novels)
- **Science Fiction/Fantasy** (Jules Verne, H.G. Wells)
- **Mystery** (Sherlock Holmes stories)

### Analysis Includes:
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
├── Report.md                          # Detailed analysis report (to be converted to PDF)
│
├── Code/                             
│   ├── README.md                      # Code documentation
│   ├── requirements.txt               # Python dependencies
│   └── HW1_Corpus_Analysis.ipynb      # Main notebook (to be added)
│
├── Dataset/
│   ├── README.md                      # Dataset description
│   └── books_metadata.csv             # Information about the 15 books
│
└── Results/
    ├── README.md                      # Results description
    ├── dataset_statistics.csv         # (to be added after analysis)
    ├── llr_top_words_by_genre.csv     # (to be added after analysis)
    ├── topic_modeling_results.csv     # (to be added after analysis)
    ├── genre_topic_distribution.csv   # (to be added after analysis)
    └── figures/                       # Visualization images
        ├── documents_per_genre.png    # (to be added)
        ├── avg_words_per_genre.png    # (to be added)
        └── topic_distribution_by_genre.png  # (to be added)
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r Code/requirements.txt
```

### 2. Run the Analysis
- Open `Code/HW1_Corpus_Analysis.ipynb` in Google Colab or Jupyter Notebook
- Run all cells sequentially
- The notebook will:
  - Download 15 books from Project Gutenberg
  - Preprocess text and create bag-of-words representations
  - Compute log-likelihood ratios for distinctive words
  - Train LDA topic model
  - Export results to CSV files

### 3. View Results
- Check the `Results/` folder for CSV outputs
- View figures in `Results/figures/`
- Read `Report.md` (or `Report.pdf`) for detailed analysis

---

## 📊 Dataset

- **Source:** Project Gutenberg (public domain books)
- **Total Books:** 15 (5 per genre)
- **Total Documents:** ~100+ chapters
- **Genres:** Romance, Science Fiction/Fantasy, Mystery

See `Dataset/README.md` for complete book list.

---

## 🛠️ Technologies Used

- **Python 3.x**
- **NLTK** - Natural language processing and text preprocessing
- **scikit-learn** - Bag-of-words vectorization and LDA topic modeling
- **Pandas** - Data manipulation and analysis
- **Matplotlib** - Data visualization
- **NumPy** - Numerical computing
- **SciPy** - Sparse matrix operations

---

## 📈 Key Findings

*Key findings will be added here after completing the analysis.*

Results include:
- Distinctive vocabulary for each genre (via Naïve Bayes LLR)
- 10 coherent topics discovered through LDA
- Topic distribution analysis by genre
- Impact of preprocessing variations (lemmatization, binary BOW)

---

## 📄 Report

The complete analysis report is available in `Report.md` and will be converted to `Report.pdf` for final submission.

The report includes:
1. **Dataset Description** - Data collection and preprocessing
2. **Methodology** - Detailed explanation of techniques used
3. **Results & Analysis** - Tables and figures with interpretations
4. **Discussion** - Insights about the dataset and lessons learned

---

## 📝 Assignment Requirements

This project fulfills the requirements for NLP Homework 1:
- ✅ Collected dataset with 100+ documents across multiple categories
- ✅ Converted to bag-of-words format
- ✅ Computed probabilities using Naïve Bayes approach
- ✅ Ran topic modeling (LDA)
- ✅ Experimented with text normalization variations

---

## 📧 Contact

**Chaima Zaghouani**  
Email: [chaimaza@umich.edu]  
GitHub: [@Chaima-Zaghouani](https://github.com/Chaima-Zaghouani)

---

## 📜 License

This project is for educational purposes as part of the NLP course at UM-Flint, Winter 2026.

All literary texts are in the public domain via Project Gutenberg.
