# Code Documentation

This notebook contains my implementation of the corpus analysis assignment. Below I explain what I did at each step and the decisions I made along the way.

---

## Step 1: Dataset Collection

I chose to analyze classic literature from Project Gutenberg, organizing 15 books into three genres: Romance (Jane Austen), Science Fiction/Fantasy (H.G. Wells and Jules Verne), and Mystery (Sherlock Holmes stories). I picked these because I was curious how different these genres would look computationally, and all the texts are freely available in the public domain.

To download the books, I wrote a simple function that fetches each book by its Project Gutenberg ID number. I added a 1-second pause between downloads to avoid hammering their servers - seemed like the polite thing to do. All 15 books downloaded successfully.

The trickiest part was splitting books into individual documents. The assignment requires at least 100 documents per category, so I split each book into chapters. I used regex patterns to find chapter markers like "CHAPTER I" or "Chapter 1", which worked well for most books. For books without clear chapter markers, I split them into chunks of about 3000 characters. I also filtered out any segments shorter than 500 characters to avoid random fragments.

This gave me 571 total documents - way more than the 100 minimum. Mystery ended up with the most (235) because some Sherlock Holmes books are collections of short stories that got split into many small pieces.

---

## Step 2: Bag-of-Words Conversion

### Preprocessing Pipeline

I built a TextPreprocessor class that applies these steps in order:

1. **Lowercase everything** - This was essential. Without it, "Emma" at the start of a sentence and "emma" in the middle would be counted as different words, which doesn't make sense for bag-of-words.

2. **Tokenize** - I used NLTK's word_tokenize() instead of just splitting on spaces because it handles punctuation better and deals with contractions properly.

3. **Remove punctuation** - I filtered out anything that isn't alphanumeric. Keeps the focus on actual words rather than formatting.

4. **Remove numbers** - Chapter numbers and dates didn't seem useful for distinguishing between genres, so I took them out.

5. **Filter short words** - I removed anything shorter than 3 characters. This gets rid of noise like "a", "an", "is", "to" while keeping important short words like "sea" and "sir".

6. **Remove stopwords** - This was the most important decision. My first attempt without stopword removal was a disaster - the topics were dominated by words like "the", "and", "was" which told me absolutely nothing. After removing stopwords using NLTK's English list, the topics became immediately interpretable. This single step made the biggest difference in quality.

7. **Lemmatization (optional)** - I tested this in Configuration 2, but ended up not using it in my main analysis. It barely changed anything because the most distinctive words in my corpus are character names, which are already in their base form. Adding lemmatization just increased processing time without improving results.

### Vectorization

I created three different bag-of-words representations using scikit-learn's vectorizers:

**Count-based (baseline):** This counts how many times each word appears in each document. I used this for my main analysis.

**TF-IDF:** This weights words by how unique they are across documents. I tested this but didn't end up using it much.

**Binary:** This just marks whether a word appears or not (1 or 0), ignoring frequency. I tested this in Configuration 3.

For all three, I used these parameters:
- max_features=5000: Limits vocabulary to the 5000 most common words. This keeps things manageable while capturing most of the important vocabulary.
- min_df=2: Words have to appear in at least 2 documents. This filters out typos and extremely rare words.
- max_df=0.8: Words appearing in more than 80% of documents are excluded. These are basically stopwords I missed.

These filters were really important for getting clean results. Without them, the vocabulary was cluttered with noise.

---

## Step 3: Naïve Bayes - Log-Likelihood Ratios

Following the homework formula, I calculated how distinctive each word is to each genre using log-likelihood ratios:

**LLR(w, c) = log(P(w|c)) - log(P(w|Co))**

This tells you how much more likely a word is to appear in one genre versus the others.

To calculate the probabilities, I used add-one smoothing like the homework recommended:

**P(w|c) = (count(w, c) + 1) / (total_words_in_c + |V|)**

The "+1" in the numerator and "+5000" in the denominator (vocabulary size) prevents zero probabilities for words that never appear in a genre.

For each genre, I calculated the LLR for all 5000 words and sorted them to find the top 10 most distinctive.

The results were interesting - character names dominated all three genres. For Mystery it was Holmes, Sherlock, Watson. For Romance it was Emma, Elinor, Darcy. For Science Fiction it was Fogg, Nemo, Passepartout. This makes sense for classic literature where characters are central to the stories, but it was still surprising that thematic vocabulary didn't show up more.

---

## Step 4: Topic Modeling with LDA

I used scikit-learn's LatentDirichletAllocation to find hidden topics in the corpus. I didn't implement LDA myself - just used their library.

**Choosing the number of topics:**

I tested k=5, 8, 10, and 12 topics. Looking at perplexity scores, k=8 was technically the best (lowest perplexity at 1859.71). But when I actually looked at the topics, k=10 gave me more distinct and interpretable results. Some of the k=8 topics seemed to blur together. This taught me that you can't just trust the metrics - you have to look at the actual output and use your judgment.

I went with k=10 topics.

**Model parameters:**

- n_components=10: Number of topics (my choice based on testing)
- max_iter=30: Enough iterations for the model to converge
- learning_method='online': Faster than batch learning for my dataset size
- random_state=42: Fixed seed so I get the same results every time I run it
- n_jobs=-1: Use all my CPU cores to speed things up

**Labeling the topics:**

After the model ran, I looked at the top 10 words in each topic and manually assigned labels. Some were obvious - Topic 9 had words like "elizabeth", "darcy", "bennet" so I labeled it "Pride & Prejudice". Topic 5 had "holmes", "watson" so clearly "Sherlock Holmes". Topic 2 had general words like "came", "went", "saw" that appear everywhere, so I called it "General Narrative".

The coolest finding was that LDA separated individual books within the same genre. Even though I labeled five Jane Austen novels as just "Romance", the model discovered separate topics for Pride & Prejudice, Emma, and Sense & Sensibility. It can tell different books apart even by the same author!

**Topic distribution by genre:**

Following the homework requirements, I calculated the average topic distribution for each genre. Mystery was dominated by the Sherlock Holmes topic at 93.5% - almost a perfect cluster. Romance was split between Sense & Sensibility (50%) and Female Characters (35%). Science Fiction was mostly Sea Adventure (67%) because three of the five books are Jules Verne sea stories.

---

## Step 5: Experimentation

The homework required testing at least one text normalization variation and one bag-of-words variation.

**Configuration 1 (Baseline):**
- Preprocessing: Everything I described above, NO lemmatization
- BOW: Count-based
- This is what I used for my main analysis

**Configuration 2 (Normalization Test):**
- Preprocessing: Added lemmatization using NLTK's WordNetLemmatizer
- BOW: Count-based

The results barely changed. The top 10 distinctive words were almost identical. Vocabulary size stayed at 5000 (because of the max_features cap). The only minor differences were some verb forms getting consolidated, but since most of my distinctive words are proper names anyway, lemmatization didn't help.

**Conclusion:** For this corpus, lemmatization wasn't worth the extra processing time. The distinctive features are character names that don't benefit from lemmatization.

**Configuration 3 (BOW Test):**
- Preprocessing: Same as baseline (no lemmatization)
- BOW: Binary (presence/absence instead of counts)

This shifted the rankings a bit. In Mystery, secondary characters like Hopkins moved up because even though they're mentioned less frequently than Holmes, they appear in many different documents. In Romance, thematic words like "sisters", "civility", "daughters" entered the top 10, replacing some character names.

**Conclusion:** Binary representation emphasizes vocabulary diversity (appearing in many documents) over frequency (appearing many times). For my analysis, count-based gave more interpretable results because it properly weights the importance of central characters who are mentioned repeatedly.

I stuck with Configuration 1 (count-based, no lemmatization) for my final analysis.

---

## Key Decisions Summary

**Stopword removal:** The single most important preprocessing step. Without it, the topics were garbage. With it, everything became interpretable.

**Lemmatization:** Tested it, didn't use it. Minimal impact on a corpus where the distinctive features are already proper names.

**Vocabulary filtering (min_df, max_df):** Critical for removing noise and overly common words. Significantly improved topic quality.

**Number of topics:** Chose k=10 based on both perplexity and manual inspection. Sometimes the metrics point one way but your eyes tell you something different - trust your judgment.

**BOW representation:** Count-based worked best for literary text analysis. Binary is interesting for studying vocabulary diversity but less useful for understanding what makes genres distinctive.

---

## Libraries Used

- **requests** - Downloaded books from Project Gutenberg
- **NLTK** - Tokenization, stopwords, lemmatization
- **scikit-learn** - Bag-of-words vectorization (CountVectorizer, TfidfVectorizer), LDA topic modeling
- **pandas** - Data manipulation and aggregation
- **numpy** - Numerical operations
- **matplotlib** - All visualizations
- **tqdm** - Progress bars during preprocessing
- **re** - Regular expressions for finding chapter markers

I didn't implement LDA myself - used sklearn's implementation as allowed in the homework.

---

## Runtime

The whole notebook runs in about 10-15 minutes on Google Colab. The slowest part is downloading the 15 books (because of the 1-second delays). Preprocessing 571 documents takes about 8 seconds. Training each LDA model takes about 30 seconds.

Everything is reproducible because I set random_state=42 everywhere.
