# Results

This folder has all the outputs from my corpus analysis.

---

## Files in This Folder

### CSV Files

**dataset_statistics.csv**
- Summary statistics for each genre (number of documents, average words, standard deviation, min/max)
- Shows that Mystery has the most documents (235) but shortest average length (1,540 words)
- Romance and Sci-Fi have longer chapters on average (around 2,500-2,700 words)

**llr_top_words_by_genre.csv**
- Top 10 distinctive words per genre with their log-likelihood ratio scores
- Mystery: holmes (8.33), sherlock (6.56), watson (6.28)
- Romance: emma (6.83), elinor (6.64), marianne (6.44), darcy (6.17)
- Sci-Fi: fogg (7.49), passepartout (7.06), nemo (7.00)
- Interesting finding: character names totally dominate all three genres

**topic_modeling_results.csv**
- All 10 discovered topics from LDA with their labels and top words
- Includes the labels I manually assigned like "Pride & Prejudice", "Sherlock Holmes", "Sea Adventure"
- Each topic has the top 10 words with their probabilities (normalized)

**genre_topic_distribution.csv**
- Average topic distribution for each genre
- Shows which topics are most prevalent in each genre
- Mystery is 93.5% dominated by the "Sherlock Holmes" topic - super clean clustering!

### Figures

**documents_and_words_by_genre.png** - Two side-by-side bar charts:
- Left: Document counts by genre (Mystery has most at 235)
- Right: Average word counts by genre (Sci-Fi and Romance around 2,500-2,700, Mystery only 1,540)

**topic_distribution_by_genre.png** - Grouped bar chart showing how the 10 topics distribute across the three genres
- Mystery's huge red bar at Topic 5 (Sherlock Holmes) is really obvious - 93.5%!
- Romance spreads across Topics 3 and 4 (Female Characters and Sense & Sensibility)
- Sci-Fi dominated by Topic 6 (Sea Adventure) at 67.4%

---

## Key Findings

### Distinctive Words (Naïve Bayes LLR)

The log-likelihood ratio analysis successfully identified genre-specific vocabulary, though I was surprised that character names dominated over thematic words:

**Mystery:** holmes, sherlock, watson, lestrade, moor, baskerville
- Reflects the recurring cast across Sherlock Holmes stories
- Very character-focused detective narratives
- "moor" stands out because of "The Hound of the Baskervilles"

**Romance:** emma, elinor, marianne, anne, darcy, elizabeth, bennet
- Each name corresponds to a different Jane Austen novel
- Shows how character-driven these novels are
- No thematic words like "love" or "marriage" in the top 10

**Science Fiction/Fantasy:** fogg, passepartout, nemo, conseil, kemp, phileas
- Mix of character names and a little thematic vocabulary (submarine, captain)
- Reflects adventure and exploration themes
- Character names from different books (Jules Verne and H.G. Wells)

### Topic Modeling (LDA)

The LDA model with k=10 topics did a really good job separating individual books within genres:

**Book-specific topics I identified:**
- Topic 0: The Invisible Man (mystery elements - hall, stranger, door)
- Topic 1: Emma (elton, churchill, weston, emma)
- Topic 4: Sense & Sensibility (elinor, marianne)
- Topic 5: Sherlock Holmes (holmes, sir, watson)
- Topic 6: Sea Adventure (captain, fogg, nemo, passepartout)
- Topic 7: The Invisible Man (sci-fi elements - kemp, invisible, marvel)
- Topic 9: Pride & Prejudice (elizabeth, darcy, bennet)

**Thematic topics:**
- Topic 2: General narrative language shared across all genres (came, went, saw, seemed)
- Topic 3: Female-focused characters (miss, emma, anne)
- Topic 8: Romance relationships (this one's confusing with words like "stain", "band", "system")

**Cool finding:** The Invisible Man appears in both Topic 0 (mystery) and Topic 7 (sci-fi), showing it actually bridges both genres!

### Topic-Genre Relationships

**Romance:** Dominated by Sense & Sensibility (49.57%) and Female Characters (35.25%)
- Spreads across multiple topics because each Jane Austen book has different characters
- Pride & Prejudice topic is only 11.86% even though it's one of the five books

**Science Fiction/Fantasy:** Dominated by Sea Adventure (67.42%)
- Makes sense since 3 of the 5 books are Jules Verne sea stories
- The Invisible Man topics are much smaller (5-6% combined) because it's shorter

**Mystery:** Almost entirely Sherlock Holmes (93.50%)
- Insanely clean clustering
- Shows how consistent Doyle's vocabulary is across all his stories
- All 5 books use the same recurring characters (Holmes, Watson, Lestrade)

### Experimentation Results

**Lemmatization (Config 2):** Minimal impact
- Vocabulary size stayed at 5000 words
- Top distinctive words were almost identical
- Makes sense because character names don't get lemmatized
- Not worth the extra processing time for this corpus

**Binary BOW (Config 3):** Some interesting shifts
- Secondary characters like "hopkins" moved up in rankings
- Thematic words like "sisters", "civility", "daughters" appeared in Romance top 10
- Emphasizes vocabulary diversity (appearing in many docs) over frequency (appearing many times)
- Count-based still gave more interpretable results for this analysis

---

## What Worked Well

✅ **Stopword removal** - The most critical preprocessing step. Without it, topics were garbage (dominated by "the", "and", "was")

✅ **Vocabulary filtering** - The `min_df=2` and `max_df=0.8` parameters effectively removed noise

✅ **LDA topic discovery** - Successfully separated individual books even within the same genre and author

✅ **Genre clustering** - Mystery showed especially clean separation (93.5% single topic)

✅ **Number of topics** - k=10 was more interpretable than k=8 even though k=8 had better perplexity

## Limitations

⚠️ **Character name dominance** - LLR analysis captured character names over thematic vocabulary. Interesting but not what I initially expected

⚠️ **Document size inconsistency** - Some "chapters" are entire books (like The Time Machine = 1 chapter), others are tiny fragments (The Sign of the Four = 193 chapters). This is a limitation of my chapter-splitting approach

⚠️ **Small corpus** - Only 15 books limits how much I can generalize these findings

⚠️ **Topic 8 confusion** - I'm still not totally sure what this topic represents with words like "stain", "band", "system"

---

## Technical Notes

- All probabilities in topic models are normalized
- LLR scores use add-one smoothing as specified in the homework
- Topic model parameters: k=10, max_iter=30, random_state=42
- Perplexity for k=10 model: 1869.57 (k=8 was better at 1859.71, but k=10 was more interpretable)
- Chose k=10 over k=8 based on manual inspection, not just metrics

---

## Reproducibility

All results can be reproduced by running the notebook in `Code/HW1_Corpus_Analysis.ipynb`. The random seed is set to 42, so running it multiple times should give identical results.

Runtime: About 10-15 minutes on Google Colab (includes downloading the 15 books)

---

## More Details

See `Report.md` in the root folder for detailed analysis and interpretation of these results.

See `Code/README.md` for implementation details and methodology.
