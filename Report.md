# NLP Homework 1: Corpus Analysis Report

**Student Name:** [Your Name Here]  
**Course:** Natural Language Processing  
**Semester:** Winter 2026  
**Date:** February 8, 2026

---

## 1. Dataset

### 1.1 Dataset Selection and Rationale

For this corpus analysis project, I chose to analyze classic literature from **Project Gutenberg**, focusing on three distinct genres: **Romance**, **Science Fiction/Fantasy**, and **Mystery**.

**Why I chose this dataset:**

[FILL IN: Write 2-3 sentences explaining why you chose these genres. For example:
"I selected these three genres because they represent distinct narrative styles and thematic elements that should be quantitatively distinguishable through NLP analysis. Romance novels focus on character relationships, science fiction emphasizes adventure and exploration, and mystery stories center on investigation and deduction. This diversity makes the corpus ideal for testing bag-of-words and topic modeling techniques."]

### 1.2 Data Collection Process

I collected **15 books** from Project Gutenberg's public domain collection:

**Romance (5 books - Jane Austen):**
- Pride and Prejudice (ID: 1342)
- Emma (ID: 158)
- Sense and Sensibility (ID: 161)
- Persuasion (ID: 105)
- Northanger Abbey (ID: 121)

**Science Fiction/Fantasy (5 books):**
- The Time Machine by H.G. Wells (ID: 35)
- The War of the Worlds by H.G. Wells (ID: 36)
- The Island of Doctor Moreau by H.G. Wells (ID: 5230)
- Twenty Thousand Leagues Under the Sea by Jules Verne (ID: 164)
- Around the World in 80 Days by Jules Verne (ID: 103)

**Mystery (5 books - Sherlock Holmes by Arthur Conan Doyle):**
- The Adventures of Sherlock Holmes (ID: 1661)
- The Hound of the Baskervilles (ID: 2097)
- A Study in Scarlet (ID: 244)
- The Sign of the Four (ID: 108)
- The Valley of Fear (ID: 2852)

**Collection method:** Books were downloaded programmatically using Python's `requests` library with appropriate delays (1 second between downloads) to respect Project Gutenberg's servers.

### 1.3 Document Splitting Strategy

Each book was split into **chapters**, with each chapter treated as a separate document.

**Splitting process:**
1. Removed Project Gutenberg headers and footers using regex patterns
2. Identified chapter boundaries using patterns like "CHAPTER I", "Chapter 1", etc.
3. For books without clear chapter markers, split into ~3000-character chunks
4. Filtered out segments shorter than 500 characters
5. Result: ~100-120 total documents across all genres

This approach ensures each document contains sufficient text for meaningful analysis while maintaining thematic coherence within documents.

### 1.4 Dataset Statistics

**Table 1: Dataset Size by Genre**

| Genre | Number of Documents | Avg Words per Document | Std Dev | Min Words | Max Words |
|-------|---------------------|------------------------|---------|-----------|-----------|
| Romance | [X] | [X] | [X] | [X] | [X] |
| Science_Fiction_Fantasy | [X] | [X] | [X] | [X] | [X] |
| Mystery | [X] | [X] | [X] | [X] | [X] |
| **TOTAL** | [X] | [X] | - | - | - |

*[FILL IN: Copy values from your `Results/dataset_statistics.csv` file]*

**Figure 1: Number of Documents per Genre**

[INSERT: Save your `documents_per_genre.png` figure and reference it here]

**Figure 2: Average Words per Document by Genre**

[INSERT: Save your `avg_words_per_genre.png` figure and reference it here]

**Key observations:**
- [FILL IN: Write 1-2 sentences about patterns you notice. For example: "Romance novels have slightly longer chapters on average, while Mystery stories tend to have more consistent chapter lengths with lower standard deviation."]

---

## 2. Methodology

### 2.1 Text Preprocessing

All documents underwent the following preprocessing steps in order:

1. **Tokenization** - Used NLTK's `word_tokenize()` to split text into individual tokens
2. **Lowercasing** - Converted all characters to lowercase for case-insensitive matching
3. **Punctuation Removal** - Removed all non-alphanumeric characters using `token.isalnum()`
4. **Number Removal** - Filtered out tokens that are purely numeric using `token.isdigit()`
5. **Minimum Word Length Filter** - Removed tokens shorter than 3 characters
6. **Stopword Removal** - Removed common English stopwords from NLTK's stopword list

**Implementation:** Created a custom `TextPreprocessor` class to manage these steps consistently across all experiments.

**Rationale for choices:**
- Lowercasing ensures "Romance" and "romance" are treated as the same term
- Stopword removal is essential for topic modeling to surface content words rather than function words
- Minimum length filter (3 characters) removes noise like "a", "an", "is" without losing significant content
- Number removal eliminates chapter numbers and dates that don't contribute to genre analysis

### 2.2 Bag-of-Words Representation

I created three different bag-of-words representations to compare their effectiveness:

**1. Count-based BOW (Baseline)**
- Implementation: `sklearn.feature_extraction.text.CountVectorizer`
- Represents documents as raw term frequency vectors
- Parameters: `max_features=5000`, `min_df=2`, `max_df=0.8`

**2. TF-IDF BOW**
- Implementation: `sklearn.feature_extraction.text.TfidfVectorizer`
- Weights terms by their inverse document frequency
- Same parameters as count-based

**3. Binary BOW**
- Implementation: `CountVectorizer` with `binary=True`
- Represents only presence/absence of terms (1 or 0)
- Same parameters as count-based

**Parameter justification:**
- `max_features=5000` - Limits vocabulary size for computational efficiency while retaining most important words
- `min_df=2` - Requires words to appear in at least 2 documents, filtering extremely rare words and typos
- `max_df=0.8` - Excludes words appearing in >80% of documents, removing overly common words

### 2.3 Naïve Bayes Log-Likelihood Ratio Analysis

To identify words most distinctive to each genre, I computed log-likelihood ratios using the Naïve Bayes probability framework.

**Formula:**
```
LLR(w, c) = log(P(w|c)) - log(P(w|Co))
```

Where:
- `P(w|c)` = Probability of word *w* given class *c* (target genre)
- `P(w|Co)` = Probability of word *w* given other classes *Co*

**With add-one (Laplace) smoothing:**
```
P(w|c) = (count(w, c) + 1) / (total_words_in_c + |V|)
```

Where `|V|` is the vocabulary size (5000 terms).

**Implementation details:**
- Computed probabilities for all 5000 vocabulary words across each genre
- Used add-one smoothing to avoid zero probabilities
- Sorted words by LLR in descending order
- Selected top 10 words with highest LLR for each genre

This approach identifies words that are disproportionately more common in one genre versus the others.

### 2.4 Topic Modeling with Latent Dirichlet Allocation

I used **Latent Dirichlet Allocation (LDA)** to discover latent thematic topics across the entire corpus.

**Implementation:**
- Library: `sklearn.decomposition.LatentDirichletAllocation`
- Model selection: Tested k = 5, 8, 10, 12 topics
- **Selected k = 10 topics** based on:
  - Perplexity scores (lower is better)
  - Manual inspection of topic coherence
  - Interpretability of discovered themes

**Final model parameters:**
- `n_components=10` - Number of topics
- `max_iter=30` - Maximum iterations for convergence
- `learning_method='online'` - Online variational Bayes for efficiency
- `random_state=42` - For reproducibility
- `n_jobs=-1` - Use all CPU cores

**Topic interpretation process:**
1. Extracted top 10 words per topic based on word-topic probabilities
2. Manually assigned descriptive labels based on word patterns
3. Computed average topic distribution for each genre
4. Identified top 3-5 topics per genre

### 2.5 Experimental Variations

To understand the impact of different preprocessing and representation choices, I tested:

**Preprocessing variations:**
1. **Baseline (Config 1):** No lemmatization
2. **Config 2:** With lemmatization using NLTK's `WordNetLemmatizer`
   - Reduces words to base forms (e.g., "running" → "run", "better" → "good")

**BOW representation variations:**
1. **Count-based (Baseline):** Raw term frequencies
2. **Binary:** Presence/absence only (emphasizes vocabulary diversity over frequency)

For each configuration, I re-ran the entire pipeline (BOW creation → Naïve Bayes LLR → LDA topic modeling) and compared results.

---

## 3. Results and Analysis

### 3.1 Naïve Bayes: Distinctive Words by Genre

**Table 2: Top 10 Distinctive Words by Genre (Log-Likelihood Ratios)**

| Rank | Romance | LLR | Science Fiction/Fantasy | LLR | Mystery | LLR |
|------|---------|-----|-------------------------|-----|---------|-----|
| 1 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 2 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 3 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 4 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 5 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 6 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 7 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 8 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 9 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |
| 10 | [word] | [X.XX] | [word] | [X.XX] | [word] | [X.XX] |

*[FILL IN: Copy data from your `Results/llr_top_words_by_genre.csv` file]*

**Analysis:**

**Romance genre:** [FILL IN: Write 2-3 sentences about what the distinctive words reveal. For example: "The most distinctive words in Romance novels are primarily character names (Emma, Elizabeth, Darcy, Bennet) and relationship-related terms (marriage, affection). This reflects the character-driven nature of Jane Austen's narratives and the thematic focus on social relationships and matrimony in Regency-era England."]

**Science Fiction/Fantasy genre:** [FILL IN: Describe the distinctive vocabulary]

**Mystery genre:** [FILL IN: Describe the distinctive vocabulary]

### 3.2 Topic Modeling Results

**Table 3: Discovered Topics from LDA (10 Topics)**

| Topic ID | Topic Label | Top 10 Words (with probabilities) |
|----------|-------------|-----------------------------------|
| 0 | [Your Label] | [word1 (0.XX), word2 (0.XX), word3 (0.XX), word4 (0.XX), word5 (0.XX), ...] |
| 1 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |
| 2 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |
| 3 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |
| 4 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |
| 5 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |
| 6 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |
| 7 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |
| 8 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |
| 9 | [Your Label] | [word1 (0.XX), word2 (0.XX), ...] |

*[FILL IN: Copy from your `Results/topic_modeling_results.csv` file and add your manual labels]*

**Analysis:**

[FILL IN: Write 2-3 paragraphs analyzing the topics. For example:
"The LDA model successfully identified 10 coherent topics that align well with specific books and thematic elements. Topics 0, 1, and 9 clearly correspond to specific Jane Austen novels (Pride & Prejudice, Emma, Sense & Sensibility), as evidenced by the character names dominating the top words. Topic 2 appears to capture general narrative elements shared across all genres, with common storytelling words like 'came', 'saw', 'time'.

Topics 5 and 6 represent the Mystery genre, with detective-related vocabulary and Sherlock Holmes character names. Topics 7 and 8 capture science fiction themes..."]

### 3.3 Topic Distribution by Genre

**Table 4: Top 5 Topics per Genre (Average Distribution)**

| Genre | Topic 1 | Prob | Topic 2 | Prob | Topic 3 | Prob | Topic 4 | Prob | Topic 5 | Prob |
|-------|---------|------|---------|------|---------|------|---------|------|---------|------|
| Romance | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] |
| Science_Fiction_Fantasy | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] |
| Mystery | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] | [Label] | [0.XX] |

*[FILL IN: Copy from your `Results/genre_topic_distribution.csv` file]*

**Figure 3: Average Topic Distribution by Genre**

[INSERT: Save your `topic_distribution_by_genre.png` figure]

**Analysis:**

[FILL IN: Write 2-3 sentences interpreting the relationships. For example:
"The genre-topic analysis reveals clear associations between specific topics and genres. Romance documents show high probabilities for Topics 0, 1, and 9 (all related to specific Austen novels), while Science Fiction/Fantasy documents are dominated by Topics 6 and 7 (adventure and exploration themes). Interestingly, Topic 2 (general narrative) appears across all three genres with moderate probability, suggesting it captures universal storytelling elements."]

### 3.4 Experimental Results

**Table 5: Impact of Different Preprocessing Configurations**

| Configuration | Description | Vocab Size | Key Changes in Results |
|---------------|-------------|------------|------------------------|
| Baseline (Config 1) | Count BOW, no lemmatization | [X] | Standard baseline results |
| Config 2 | Count BOW, with lemmatization | [X] | [FILL IN: Describe what changed] |
| Config 3 | Binary BOW, no lemmatization | [X] | [FILL IN: Describe what changed] |

*[FILL IN: Add your actual vocabulary sizes and observations]*

**Key findings from experimentation:**

[FILL IN: Write 2-3 sentences about what you learned. For example:
"Lemmatization reduced vocabulary size by approximately 4% (from ~5000 to ~4800 unique terms) by consolidating word forms, but did not dramatically change the quality of distinctive words or topics. The binary BOW representation shifted emphasis from word frequency to word presence, resulting in slightly different LLR rankings where rare but distinctive words gained more prominence. Overall, the baseline count-based approach without lemmatization produced the most interpretable results for this particular corpus."]

---

## 4. Discussion

### 4.1 Insights About the Dataset

[FILL IN: Write 2-3 paragraphs explaining what you learned about the literary genres you analyzed. Write this as if explaining to a friend who doesn't know NLP. Focus on the actual literary/genre insights, not the technical methods. Example:]

"The corpus analysis revealed clear linguistic signatures that distinguish the three literary genres. Romance novels, particularly Jane Austen's works, are characterized by an emphasis on character relationships and social interactions. The most distinctive words include character names like 'Emma,' 'Elizabeth,' and 'Darcy,' reflecting the character-driven nature of these narratives. Additionally, terms related to marriage, family, and social propriety appear frequently, highlighting the thematic focus on courtship and social relationships in Regency-era England.

Science Fiction and Fantasy literature showed a markedly different vocabulary profile, dominated by adventure and exploration terminology. Words like 'captain,' 'sea,' 'voyage,' and character names from Jules Verne's novels (Nemo, Fogg) emphasize the action-oriented and exploratory nature of these stories. The genre focuses on physical journeys and encounters with the unknown, whether underwater, through time, or around the world.

The Mystery genre, represented by Arthur Conan Doyle's Sherlock Holmes stories, exhibited a vocabulary centered on investigation and deduction. Detective-related terms, character names (Holmes, Watson), and words associated with crime and mystery-solving dominate this genre. The topic modeling successfully captured the logical, puzzle-solving nature of these narratives."

### 4.2 Personal Lessons Learned

[FILL IN: Write 2-3 paragraphs about what YOU personally learned while completing this assignment. Include technical insights, challenges, surprises, and ideas for improvement. Example:]

"This assignment provided valuable hands-on experience with fundamental NLP techniques and highlighted the importance of preprocessing decisions. I learned that stopword removal is absolutely critical for topic modeling - my initial attempts without stopword removal produced topics dominated by function words like 'the,' 'and,' 'was,' which provided no useful information. The quality of results improved dramatically once I removed stopwords and applied appropriate vocabulary filtering through the min_df and max_df parameters.

One of the biggest challenges I encountered was dealing with inconsistent chapter markers across different books. Not all Project Gutenberg books use the same formatting conventions, which required implementing fallback logic to split books by character count when regex patterns failed to identify chapters. I also found that LDA topic quality was highly sensitive to the number of topics chosen. Testing multiple values of k (5, 8, 10, 12) and manually inspecting the coherence of resulting topics was essential to finding the optimal configuration.

A surprising finding was that lemmatization had less impact than I expected on the final results. While it did reduce vocabulary size by consolidating word forms, the distinctive words and topic quality remained largely similar. This suggests that for this particular corpus, the additional complexity of lemmatization may not be necessary. If I were to extend this project, I would incorporate bigrams and trigrams to better capture phrases like 'Sherlock Holmes' or 'twenty thousand leagues,' and I would experiment with other topic modeling approaches like Non-negative Matrix Factorization (NMF) to compare results."

---

## 5. Conclusion

[FILL IN: Write a brief 1-paragraph conclusion summarizing your project. Example:]

"This corpus analysis successfully applied NLP techniques to quantify literary differences across three classic genres. The Naïve Bayes log-likelihood ratio analysis identified genre-specific vocabulary that aligns with the thematic and stylistic characteristics of Romance, Science Fiction/Fantasy, and Mystery literature. LDA topic modeling revealed both book-specific and thematic patterns, demonstrating that computational methods can surface meaningful literary patterns that complement traditional qualitative analysis. The experimentation phase highlighted the importance of preprocessing choices, particularly stopword removal and vocabulary filtering, while showing that some techniques like lemmatization may have minimal practical impact on certain corpora. Overall, this assignment demonstrated the power of bag-of-words models and unsupervised learning for literary analysis."

---

## Appendix

### A. Code Repository
Full code and documentation: https://github.com/Chaima-Zaghouani/NLP-Homework-01-Corpus-Analysis

### B. Results Files
All results available in the `Results/` folder:
- `dataset_statistics.csv`
- `llr_top_words_by_genre.csv`
- `topic_modeling_results.csv`
- `genre_topic_distribution.csv`

### C. Software and Libraries Used
- Python 3.x
- NLTK 3.8+ (tokenization, stopwords, lemmatization)
- scikit-learn 1.3+ (vectorization, LDA)
- Pandas 2.0+ (data manipulation)
- Matplotlib 3.7+ (visualization)
- NumPy 1.24+ (numerical operations)
- SciPy 1.10+ (sparse matrices)
- Requests 2.31+ (downloading books)
