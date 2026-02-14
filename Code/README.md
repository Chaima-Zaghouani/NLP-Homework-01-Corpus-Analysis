# Code Documentation

This notebook has all my code for the corpus analysis assignment. Below I explain what I did at each step and why I made certain decisions.

---

## Step 1: Dataset Collection

I picked classic literature from Project Gutenberg and organized 15 books into three genres: Romance (Jane Austen novels), Science Fiction/Fantasy (H.G. Wells and Jules Verne), and Mystery (Sherlock Holmes stories). I chose these because I was curious how different these genres would look computationally, and everything's freely available in the public domain which made it easy to work with.

To download the books, I wrote a function that fetches each one by its Project Gutenberg ID. I added a 1-second pause between downloads because I didn't want to hammer their servers - seemed like the polite thing to do. All 15 books downloaded successfully on the first try, which was nice.

The trickiest part was splitting books into documents. The assignment needs at least 100 documents per category, so I split each book into chapters. I used regex patterns to find chapter markers like "CHAPTER I" or "Chapter 1", which worked well for most books. For books without clear chapter markers (some of them don't have consistent formatting), I split them into chunks of about 3000 characters. I also filtered out anything shorter than 500 characters to avoid random fragments.

This gave me 571 total documents - way more than the 100 minimum. Mystery ended up with the most (235) because "The Adventures of Sherlock Holmes" is actually a collection of short stories, and "The Sign of the Four" split into 193 tiny chapters for some reason. Looking at the output, some books like "The Time Machine" and "The War of the Worlds" only got 1 chapter each, which means they didn't have clear chapter markers and got treated as single documents. That's a limitation of my splitting approach.

---

## Step 2: Bag-of-Words Conversion

### Preprocessing Pipeline

I built a TextPreprocessor class that applies these steps in order:

1. **Lowercase everything** - Essential. Without it, "Emma" at the start of a sentence and "emma" in the middle would count as different words, which makes no sense for bag-of-words.

2. **Tokenize** - Used NLTK's word_tokenize() instead of just splitting on spaces because it handles punctuation better and deals with contractions properly.

3. **Remove punctuation** - Filtered out anything that isn't alphanumeric. Keeps the focus on actual words.

4. **Remove numbers** - Chapter numbers and dates didn't seem relevant for genre classification, so I took them out.

5. **Filter short words** - Removed anything shorter than 3 characters. This gets rid of noise like "a", "an", "is", "to" while keeping important short words like "sea" and "sir".

6. **Remove stopwords** - This was the most important step. More on this in the experimentation section, but basically: without stopword removal, everything breaks.

7. **Lemmatization (optional)** - I tested this in Config 2 experimentation, but didn't use it in my main analysis. Barely made any difference for this corpus.

### Vectorization

I created three different bag-of-words representations:

**Count-based (baseline):** Counts how many times each word appears in each document. I used this for my main analysis.

**TF-IDF:** Weights words by how unique they are across documents. I tested this but didn't use it much in the final analysis.

**Binary:** Just marks whether a word appears or not (1 or 0), ignoring frequency. I tested this in Configuration 3.

For all three, I used these parameters:
- `max_features=5000`: Limits vocabulary to the 5000 most common words
- `min_df=2`: Words have to appear in at least 2 documents (filters out typos)
- `max_df=0.8`: Words appearing in more than 80% of documents are excluded (catches missed stopwords)

These filters were really important. Without them, the vocabulary was full of junk.

---

## Step 3: Naïve Bayes - Log-Likelihood Ratios

I calculated how distinctive each word is to each genre using the formula from the homework:

**LLR(w, c) = log(P(w|c)) - log(P(w|¬c))**

This tells you how much more likely a word is to appear in one genre versus the others.

For the probabilities, I used add-one smoothing:

**P(w|c) = (count(w, c) + 1) / (total_words_in_c + |V|)**

The "+1" in the numerator and "+5000" in the denominator (vocabulary size) prevents division by zero for words that never appear in a genre.

For each genre, I calculated the LLR for all 5000 words and sorted them to find the top 10 most distinctive.

The results were interesting - character names totally dominated. For Mystery: holmes, sherlock, watson, lestrade. For Romance: emma, elinor, marianne, anne, darcy. For Science Fiction: fogg, passepartout, nemo, conseil. 

I was actually surprised that thematic words like "love" or "murder" didn't show up at all in the top 10. It's all just character names. I guess this makes sense for classic literature where characters are super central to the stories and get mentioned constantly, but I still expected more variety.

---

## Step 4: Topic Modeling with LDA

I used scikit-learn's LatentDirichletAllocation to find hidden topics. I didn't implement LDA from scratch - just used their library as allowed in the assignment.

**Choosing the number of topics:**

I tested k=5, 8, 10, and 12. Based on perplexity scores:
- k=5: 1928.97
- k=8: 1859.71 (best score)
- k=10: 1869.57
- k=12: 1899.32

Even though k=8 had the lowest perplexity, when I actually looked at the topics, k=10 gave me more distinct and interpretable results. Some of the k=8 topics seemed to blur together. This taught me that you can't just blindly trust the metrics - you need to look at the actual output and use your judgment.

I went with k=10.

**Model parameters:**
- `n_components=10`: Number of topics
- `max_iter=30`: Enough iterations to converge
- `learning_method='online'`: Faster than batch learning
- `random_state=42`: Fixed seed for reproducibility
- `n_jobs=-1`: Use all CPU cores

**Labeling the topics:**

After training, I looked at the top 10 words in each topic and manually assigned labels. Some were super obvious:
- Topic 9: "elizabeth, darcy, bennet, bingley, jane" → clearly Pride & Prejudice
- Topic 5: "holmes, sir" → Sherlock Holmes
- Topic 6: "captain, fogg, passepartout, nemo, sea" → Jules Verne sea adventures

Topic 2 had general words like "came", "went", "saw" that appear everywhere, so I called it "General Narrative". Topic 8 was confusing with words like "stain", "band", "system" - I'm still not totally sure what that one represents.

The coolest finding was that LDA separated individual books within the same genre. Even though I labeled all five Jane Austen novels as just "Romance", the model discovered separate topics for Pride & Prejudice, Emma, and Sense & Sensibility. It can distinguish between different books by the same author just based on character names and vocabulary!

**Topic distribution by genre:**

Mystery was dominated by the Sherlock Holmes topic at 93.5% - an insanely high concentration. That's basically a perfect cluster. Romance split between Sense & Sensibility (49.57%) and Female Characters (35.25%). Science Fiction was mostly Sea Adventure (67.42%) because three of the five books are Jules Verne sea stories.

---

## Step 5: Experimentation

The homework required at least one text normalization experiment and one BOW representation experiment. I tested two configs:

**Configuration 1 (Baseline):**
- Preprocessing: Standard pipeline with stopwords=True, no lemmatization
- BOW: Count-based
- This is what I used for my main analysis

**Configuration 2 (Lemmatization Test):**
- Preprocessing: Added lemmatization using NLTK's WordNetLemmatizer
- BOW: Count-based

Looking at the results, lemmatization barely changed anything. The top 10 distinctive words were almost identical:
- Mystery: holmes, sherlock, watson, lestrade, moor, baskerville, mortimer, stapleton, inspector, barrymore
- Romance: emma, elinor, marianne, anne, weston, darcy, elton, knightley, elizabeth, bennet
- Science Fiction: fogg, passepartout, nemo, conseil, kemp, phileas, ned, aouda, submarine, canadian

The vocabulary size stayed at 5000 (because of the max_features cap). I think lemmatization didn't help much because most of my distinctive words are proper names, which are already in their base form and don't get lemmatized anyway.

**Conclusion:** For this corpus, lemmatization wasn't worth it.

**Configuration 3 (Binary BOW Test):**
- Preprocessing: Same as baseline (no lemmatization)
- BOW: Binary (presence/absence instead of counts)

This changed the rankings more noticeably:
- Mystery: holmes, sherlock, watson, lestrade, hopkins, inspector, client, norwood, stanley, moor
- Romance: sisters, pleasing, civility, emma, daughters, bennet, woodhouse, darcy, dashwood, elinor
- Science Fiction: conseil, fogg, nemo, phileas, passepartout, submarine, aronnax, aouda, hull, fathoms

In Mystery, secondary characters like "hopkins" moved up because even though they're not mentioned as frequently as Holmes, they appear in many different documents. In Romance, thematic words like "sisters", "civility", "daughters" entered the top 10, replacing some character names.

**Conclusion:** Binary representation emphasizes vocabulary diversity (appearing in many documents) over frequency (appearing many times). For literary analysis, count-based gave more interpretable results because it properly weights the importance of central characters who get mentioned repeatedly.

I stuck with Configuration 1 for my final analysis.

---

## What I Actually Learned

**Stopword removal is critical:** This can't be emphasized enough. In an experiment I ran (not shown in this notebook output, but I tested it), when I set `remove_stopwords=False`, the topics became completely useless - dominated by "her", "she", "their", "the", etc. With stopword removal, everything became immediately interpretable. This single step made the biggest difference in quality.

**Vocabulary filtering matters:** The min_df and max_df parameters are really important. They filter out noise (rare words and typos) and overly common words (missed stopwords). Without these, the vocabulary was cluttered.

**Metrics don't tell the whole story:** K=8 had better perplexity than k=10, but k=10 gave more interpretable topics when I actually looked at them. Always check the actual output, don't just trust the numbers.

**Character names dominate classic literature:** This was surprising to me. I expected more thematic vocabulary, but it turns out character names are the most distinctive feature of these books. Makes sense in retrospect since classic authors created memorable characters who get mentioned constantly.

**LDA is smarter than I thought:** It not only separated genres but also separated individual books within the same genre and author. Pretty cool.

---

## Key Decisions Summary

- **Stopword removal:** Absolutely essential. Without it, everything breaks.
- **Lemmatization:** Tested it, minimal impact, didn't use it.
- **Vocabulary filtering:** `min_df=2`, `max_df=0.8` were crucial for quality.
- **Number of topics:** k=10 based on both metrics and manual inspection.
- **BOW representation:** Count-based worked best for this analysis.
- **Document splitting:** Regex chapter detection with fallback to 3000-char chunks. Works okay but not perfect (some books got 1 chapter, others got 193).

---

## Libraries Used

- **requests** - Downloaded books from Project Gutenberg
- **NLTK** - Tokenization, stopwords, lemmatization
- **scikit-learn** - CountVectorizer, TfidfVectorizer, LatentDirichletAllocation
- **pandas** - Data wrangling and statistics
- **numpy** - Math operations
- **matplotlib** - Visualizations
- **tqdm** - Progress bars
- **re** - Regex for chapter splitting

I didn't implement LDA myself - used sklearn's implementation as the homework allows.

---

## Runtime

The whole notebook runs in about 10-15 minutes on Google Colab:
- Downloading 15 books: ~20 seconds (with 1-second delays between downloads)
- Preprocessing 571 documents: ~7-8 seconds
- Training each LDA model: ~30 seconds
- Everything else: ~1-2 minutes

Everything's reproducible because I set `random_state=42` everywhere.

---

## Files Created

The notebook exports these CSV files:
1. `dataset_statistics.csv` - Document counts and word statistics by genre
2. `llr_top_words_by_genre.csv` - Top 10 distinctive words for each genre
3. `topic_modeling_results.csv` - All 10 topics with their top words and probabilities
4. `genre_topic_distribution.csv` - Average topic distribution for each genre

It also creates two visualizations:
- Bar charts showing number of documents and average words per genre
- Topic distribution by genre (grouped bar chart)
