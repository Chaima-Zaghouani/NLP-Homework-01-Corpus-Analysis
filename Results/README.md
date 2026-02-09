# Results

This folder contains all the outputs from my corpus analysis.

---

## 📊 Files in This Folder

### CSV Files

1. **dataset_statistics.csv**
   - Summary statistics for each genre (number of documents, average words, min/max)
   - Shows that Mystery has the most documents (235) but shortest average length (1,540 words)
   - Romance and Sci-Fi have longer chapters on average

2. **llr_top_words_by_genre.csv**
   - Top 10 distinctive words per genre with their log-likelihood ratio scores
   - Interesting finding: character names dominate all three genres
   - Mystery: holmes, sherlock, watson
   - Romance: emma, elinor, darcy
   - Sci-Fi: fogg, nemo, passepartout

3. **topic_modeling_results.csv**
   - All 10 discovered topics from LDA with their labels and top words
   - Includes manually assigned labels like "Pride & Prejudice", "Sherlock Holmes", "Sea Adventure"
   - Each topic has the top 10 words with their probabilities

4. **genre_topic_distribution.csv**
   - Average topic distribution for each genre
   - Shows which topics are most prevalent in each genre
   - Mystery is 93.5% dominated by the "Sherlock Holmes" topic - very clean clustering!

### Figures

Located in the `figures/` subfolder:

- **documents_and_words_by_genre.png** - Two side-by-side bar charts showing document counts and average word counts by genre
- **topic_distribution_by_genre.png** - Grouped bar chart showing how the 10 topics are distributed across the three genres

---

## 📈 Key Findings Summary

### Distinctive Words (Naïve Bayes LLR)

The log-likelihood ratio analysis successfully identified genre-specific vocabulary, though I was surprised that character names dominated over thematic words:

**Mystery:** holmes (8.33), sherlock (6.56), watson (6.28), lestrade (6.24)
- Reflects the recurring cast of characters across Sherlock Holmes stories
- Very character-focused detective narratives

**Romance:** emma (6.83), elinor (6.64), marianne (6.44), anne (6.36), darcy (6.17)
- Each name corresponds to a different Jane Austen novel
- Shows character-driven nature of romance literature

**Science Fiction/Fantasy:** fogg (7.49), passepartout (7.06), nemo (7.00), conseil (6.69)
- Mix of character names and some thematic vocabulary (submarine, captain)
- Reflects adventure and exploration themes

### Topic Modeling (LDA)

The LDA model with k=10 topics did an excellent job separating individual books within genres:

**Book-specific topics identified:**
- Topic 0: The Invisible Man (Mystery elements)
- Topic 1: Emma
- Topic 4: Sense & Sensibility
- Topic 5: Sherlock Holmes
- Topic 6: Sea Adventure (Jules Verne)
- Topic 7: The Invisible Man (Sci-Fi elements)
- Topic 9: Pride & Prejudice

**Thematic topics:**
- Topic 2: General narrative language shared across all genres
- Topic 3: Female-focused characters
- Topic 8: Romance relationships

**Surprising finding:** The Invisible Man appears in both mystery (Topic 0) and sci-fi (Topic 7) topics, showing it bridges both genres!

### Topic-Genre Relationships

**Romance:** Dominated by Sense & Sensibility (49.57%) and Female Characters (35.25%)

**Science Fiction/Fantasy:** Dominated by Sea Adventure (67.42%) - makes sense since 3 of 5 books are Jules Verne sea stories

**Mystery:** Almost entirely Sherlock Holmes topic (93.50%) - extremely clean clustering, shows how consistent Doyle's vocabulary is across his stories

### Experimental Results

**Lemmatization (Config 2):** Minimal impact
- Vocabulary size unchanged (5000 words)
- Top distinctive words nearly identical
- Character names don't benefit from lemmatization
- Not worth the extra processing time for this corpus

**Binary BOW (Config 3):** Some interesting shifts
- Secondary characters gained prominence (appearing in many docs vs. frequently mentioned)
- Thematic words like "sisters", "civility" emerged in Romance top 10
- Emphasizes vocabulary diversity over frequency
- Count-based still more interpretable for this analysis

---

## 🎯 Quality Assessment

### What Worked Well

✅ **Stopword removal:** Critical for topic quality - single most important preprocessing decision

✅ **Vocabulary filtering (min_df=2, max_df=0.8):** Effectively removed noise and overly common words

✅ **LDA topic discovery:** Successfully identified individual books within same genre

✅ **Genre clustering:** Mystery genre showed especially clean separation (93.5% single topic)

### Limitations

⚠️ **Character name dominance:** LLR analysis captured character names over thematic vocabulary - interesting but not what I initially expected

⚠️ **Some outlier documents:** A few "chapters" are actually entire books that didn't split properly, creating very long documents with high word counts

⚠️ **Small corpus:** Only 15 books limits generalizability of findings

---

## 📝 Notes on Results

- All probabilities in topic models are normalized
- LLR scores use add-one smoothing as specified in homework
- Topic model used k=10 based on both perplexity (k=8 was lowest at 1859.71) and manual inspection (k=10 more interpretable)
- Random seed = 42 for reproducibility
- Perplexity for final model (k=10): 1869.57

---

## 🔄 Reproducibility

All results can be reproduced by running the complete notebook in `Code/HW1_Corpus_Analysis.ipynb`. The random seed is fixed at 42, so running the notebook multiple times should produce identical results.

Runtime: ~10-15 minutes on Google Colab (includes book downloads)

---

## 📧 Questions?

See `Report.md` in the root folder for detailed analysis and interpretation.

See `Code/README.md` for implementation details and methodology.
