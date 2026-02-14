# NLP Homework 1: Corpus Analysis Report

**Student Name:** Chaima Zaghouani  
**Course:** Natural Language Processing  
**Semester:** Winter 2026  


---

## 1. Dataset

### 1.1 Dataset Selection and Why I Picked These Books

For this project, I picked classic literature from Project Gutenberg and focused on three genres: **Romance**, **Science Fiction/Fantasy**, and **Mystery**. I chose these because they seemed like they'd have really different writing styles and vocabulary that would be easy to tell apart. Romance novels (especially Jane Austen) focus heavily on character relationships and social dynamics. Science fiction emphasizes adventure and exploration. Mystery stories center on investigation and puzzle-solving.

I was also interested in this dataset because these are all classics I've heard about but haven't really read in detail. Using NLP techniques gave me a unique way to "read" these books at scale and discover patterns I wouldn't notice from just reading one or two of them. Plus, all the texts are free and legal to use from Project Gutenberg, which made data collection straightforward.

### 1.2 How I Collected the Data

I downloaded **15 books** from Project Gutenberg's collection, choosing 5 books per genre:

**Romance (Jane Austen novels):**
- Pride and Prejudice (ID: 1342)
- Emma (ID: 158)
- Sense and Sensibility (ID: 161)
- Persuasion (ID: 105)
- Northanger Abbey (ID: 121)

**Science Fiction/Fantasy:**
- The Time Machine by H.G. Wells (ID: 35)
- The War of the Worlds by H.G. Wells (ID: 36)
- The Island of Doctor Moreau by H.G. Wells (ID: 5230)
- Twenty Thousand Leagues Under the Sea by Jules Verne (ID: 164)
- Around the World in 80 Days by Jules Verne (ID: 103)

**Mystery (Sherlock Holmes by Arthur Conan Doyle):**
- The Adventures of Sherlock Holmes (ID: 1661)
- The Hound of the Baskervilles (ID: 2097)
- A Study in Scarlet (ID: 244)
- The Sign of the Four (ID: 108)
- The Valley of Fear (ID: 2852)

**Collection method:** I wrote Python code to download books automatically using the `requests` library. To be respectful to Project Gutenberg's servers, I added a 1-second delay between each download. All 15 books downloaded successfully on the first try, which was nice.

### 1.3 Splitting Books into Documents

Each book was split into **chapters**, with each chapter treated as a separate document. This gave me a total of **571 documents** across the whole corpus.

**How the splitting worked:**
1. First, I cleaned each book by removing Project Gutenberg's standard header and footer (all the licensing info and metadata)
2. I used regex patterns to find chapter markers like "CHAPTER I", "CHAPTER 1", "Chapter II", etc.
3. For books without clear chapter markers, I split the text into chunks of about 3000 characters
4. I filtered out any segments shorter than 500 characters to avoid tiny fragments
5. Each chapter became one "document" in my corpus

The splitting worked pretty well for most books. Jane Austen's novels split nicely into 20-60 chapters each. Some of the Sherlock Holmes stories were trickier though - "The Adventures of Sherlock Holmes" is actually a collection of short stories, so it got split into many small documents. This is why Mystery ended up with more total documents than the other genres.

### 1.4 Dataset Statistics

Here's how the documents broke down by genre:

| Genre | Number of Documents | Avg Words per Document | Std Dev | Min Words | Max Words |
|-------|---------------------|------------------------|---------|-----------|-----------|
| Romance | 221 | 2551 | 1341 | 141 | 6986 |
| Science Fiction/Fantasy | 115 | 2679 | 6621 | 81 | 60076 |
| Mystery | 235 | 1540 | 6924 | 377 | 104508 |
| **TOTAL** | **571** | **2132** | - | 81 | 104508 |

**Figures: See uploaded images (documents_and_words_by_genre.png)**

Looking at these numbers, Mystery has the most documents (235) but the shortest average length (1540 words). This makes sense because many Sherlock Holmes stories are short tales. Romance novels have fewer documents (221) but longer chapters (2551 words on average), which fits with Jane Austen's style of detailed, character-driven chapters. Science Fiction/Fantasy is somewhere in the middle with 115 documents averaging 2679 words.

The massive standard deviations and max values are honestly a bit concerning - there are some extremely long "chapters" in the dataset. Looking into this, I found that a few books didn't split properly using chapter markers, so they got combined into one huge document. This is a limitation of my splitting algorithm, but it shouldn't mess up the overall analysis too much since these outliers are rare.

---

## 2. Methodology

### 2.1 Text Preprocessing

All documents went through the same preprocessing pipeline:

1. **Tokenization** - Used NLTK's `word_tokenize()` to split text into individual words
2. **Lowercasing** - Converted everything to lowercase so "The" and "the" are treated the same
3. **Punctuation Removal** - Removed all non-alphanumeric characters to focus on actual words
4. **Number Removal** - Filtered out pure numeric tokens like "123" or "1900"
5. **Minimum Word Length Filter** - Removed any words shorter than 3 characters
6. **Stopword Removal** - Removed common English stopwords like "the", "and", "is" using NLTK's list

I created a `TextPreprocessor` class to handle all these steps consistently. This was important because I wanted to test different preprocessing options later while keeping everything else the same.

**Why I made these choices:**
- **Lowercasing** was essential because I wanted "Emma" the character name to count the same as "emma" in the middle of a sentence
- **Stopword removal** turned out to be absolutely critical. More on this in the lessons learned section
- The **minimum length of 3** was a balance - I wanted to keep important short words like "sir" and "sea" while removing noise like "a", "an", "to"
- I kept **numbers out** because chapter numbers and dates didn't seem relevant to distinguishing genres

### 2.2 Bag-of-Words Representation

I created three different bag-of-words representations to compare:

**1. Count-based BOW (Baseline)**
- Used `sklearn.feature_extraction.text.CountVectorizer`
- Represents each document as a vector of word counts
- Parameters: `max_features=5000`, `min_df=2`, `max_df=0.8`

**2. TF-IDF BOW**
- Used `sklearn.feature_extraction.text.TfidfVectorizer`
- Weights words by how unique they are across documents
- Same parameters as count-based

**3. Binary BOW**
- Used `CountVectorizer` with `binary=True`
- Only tracks whether a word appears or not (1 or 0), ignoring frequency
- Same parameters as count-based

**Why these parameters:**
- `max_features=5000` - I limited the vocabulary to 5000 words to keep things manageable. This still captured most of the important vocabulary
- `min_df=2` - Words had to appear in at least 2 documents. This filtered out typos and extremely rare words
- `max_df=0.8` - Words appearing in more than 80% of documents were excluded. These are basically stopwords I missed in preprocessing

The final vocabulary size was exactly 5000 words for all three representations.

### 2.3 Naïve Bayes Log-Likelihood Ratio Analysis

To find words that are distinctive to each genre, I computed log-likelihood ratios (LLR). The idea is pretty simple: for each word, how much more likely is it to appear in one genre versus the others?

**Formula:**
```
LLR(w, c) = log(P(w|c)) - log(P(w|not_c))
```

This compares the probability of a word appearing in one genre (c) versus all other genres combined (not_c).

**With add-one smoothing:**
```
P(w|c) = (count(w, c) + 1) / (total_words_in_c + |V|)
```

The "+1" in the numerator and "+5000" in the denominator (vocabulary size) prevents zero probabilities for words that don't appear in a genre.

**Implementation:**
For each genre, I calculated the LLR for all 5000 words and sorted them to find the top 10 most distinctive. Words with high positive LLR are characteristic of that genre.

### 2.4 Topic Modeling with Latent Dirichlet Allocation

I used LDA to discover hidden themes across all 571 documents, regardless of their genre labels.

**Model selection process:**
I tried four different numbers of topics (k = 5, 8, 10, 12) and looked at perplexity scores:
- k=5: perplexity = 1928.97
- k=8: perplexity = 1859.71 (best score)
- k=10: perplexity = 1869.57
- k=12: perplexity = 1899.32

Even though k=8 had the lowest perplexity, I chose **k=10** because when I manually looked at the topics, 10 gave me more interpretable and distinct themes. Some of the topics with k=8 seemed to blur together.

**Final model parameters:**
- `n_components=10` - Number of topics
- `max_iter=30` - Iterations for convergence
- `learning_method='online'` - Online variational Bayes (faster for large datasets)
- `random_state=42` - For reproducibility
- `n_jobs=-1` - Use all CPU cores

**Topic interpretation:**
After training, I looked at the top 10 words in each topic and manually assigned labels. Some topics clearly corresponded to specific books (like "Pride & Prejudice" with words like elizabeth, darcy, bennet), while others captured broader themes (like "Sea Adventure" with words like captain, nemo, sea).

### 2.5 Experimental Variations

I tested two variations to see how they affected results:

**Preprocessing variation:**
- **Config 2:** Added lemmatization using NLTK's `WordNetLemmatizer`
  - This reduces words to their base form: "running" → "run", "better" → "good"

**BOW representation variation:**
- **Config 3:** Used binary presence/absence instead of counts

For each configuration, I re-ran the entire analysis pipeline and compared the top distinctive words and topics.

---

## 3. Results and Analysis

### 3.1 Naïve Bayes: Distinctive Words by Genre

Here are the top 10 distinctive words by genre with their log-likelihood ratios:

| Rank | Mystery | LLR | Romance | LLR | Science Fiction/Fantasy | LLR |
|------|---------|-----|---------|-----|-------------------------|-----|
| 1 | holmes | 8.33 | emma | 6.83 | fogg | 7.49 |
| 2 | sherlock | 6.56 | elinor | 6.64 | passepartout | 7.06 |
| 3 | watson | 6.28 | marianne | 6.44 | nemo | 7.00 |
| 4 | lestrade | 6.24 | anne | 6.36 | conseil | 6.69 |
| 5 | moor | 6.06 | weston | 6.17 | kemp | 6.53 |
| 6 | baskerville | 5.64 | darcy | 6.17 | phileas | 6.52 |
| 7 | stapleton | 5.48 | elton | 6.05 | ned | 6.10 |
| 8 | mortimer | 5.46 | knightley | 6.03 | aouda | 5.97 |
| 9 | inspector | 5.35 | elizabeth | 6.03 | submarine | 5.42 |
| 10 | hopkins | 5.30 | bennet | 5.93 | canadian | 5.33 |

**What I noticed:**

**Mystery genre:** The distinctive words are almost entirely character names - Holmes, Sherlock, Watson, Lestrade, Stapleton, Baskerville. This makes perfect sense for Sherlock Holmes stories, which are super character-driven detective narratives. The word "moor" stands out because it's central to "The Hound of the Baskervilles," which is set on the Dartmoor. "Inspector" is the only non-name, representing the police/detective context. These results show that Doyle's stories are tightly focused on a consistent set of characters appearing across multiple books.

**Romance genre:** Similar to Mystery, the distinctive words are mostly character names - Emma, Elinor, Marianne, Anne, Darcy, Elizabeth, Bennet. Each name corresponds to a different Jane Austen novel (Emma, Sense & Sensibility, Persuasion, Pride & Prejudice). This reflects Austen's style of creating distinct protagonists for each story. The presence of names like "Weston," "Elton," and "Knightley" (supporting characters from Emma) shows that character interactions and relationships are central to these novels.

**Science Fiction/Fantasy genre:** The pattern continues with character names (Fogg, Passepartout, Nemo, Conseil, Phileas, Ned, Aouda), but we also see some genre-specific vocabulary like "submarine" and "canadian." These words connect to the adventure and exploration themes - Nemo's submarine, the Canadian character Ned Land, Phileas Fogg's journey. The character names are from different books (Around the World in 80 Days, Twenty Thousand Leagues Under the Sea), showing the genre diversity in this category.

Overall, I was pretty surprised that proper names dominated all three genres rather than thematic vocabulary. I expected words like "love," "murder," or "adventure" to show up, but instead it's just character names everywhere. This is probably because these classic authors created such memorable, frequently-mentioned characters.

### 3.2 Topic Modeling Results

**Discovered Topics from LDA (10 Topics)**

| Topic ID | Topic Label | Top 10 Words (with probabilities) |
|----------|-------------|-----------------------------------|
| 0 | Invisible Man Mystery | hall (0.265), stranger (0.145), door (0.127), bunting (0.078), henfrey (0.078), room (0.070), went (0.066), cuss (0.057), huxter (0.057), parlour (0.057) |
| 1 | Emma Romance | elton (0.200), churchill (0.151), weston (0.131), frank (0.107), emma (0.098), harriet (0.075), maple (0.069), grove (0.063), woodhouse (0.055), fairfax (0.051) |
| 2 | General Narrative | came (0.142), people (0.124), saw (0.123), little (0.108), towards (0.104), went (0.103), black (0.078), still (0.076), seemed (0.071), like (0.071) |
| 3 | Female Characters | miss (0.129), must (0.127), emma (0.127), much (0.112), think (0.091), little (0.089), anne (0.084), never (0.082), good (0.080), every (0.079) |
| 4 | Sense & Sensibility | must (0.120), every (0.120), elinor (0.113), much (0.111), marianne (0.092), know (0.092), catherine (0.091), miss (0.090), might (0.088), though (0.083) |
| 5 | Sherlock Holmes | holmes (0.207), sir (0.120), see (0.107), may (0.087), know (0.085), come (0.083), little (0.081), must (0.081), face (0.075), two (0.073) |
| 6 | Sea Adventure | captain (0.182), fogg (0.153), passepartout (0.100), nemo (0.094), sea (0.093), two (0.084), like (0.078), ned (0.077), land (0.069), conseil (0.069) |
| 7 | Invisible Man SciFi | kemp (0.299), invisible (0.184), marvel (0.166), voice (0.081), must (0.065), adye (0.056), mariner (0.052), griffin (0.035), books (0.032), know (0.031) |
| 8 | Romance Relationships | stain (0.147), band (0.108), harriet (0.108), system (0.098), martin (0.095), emma (0.095), stare (0.091), must (0.087), miss (0.086), likeness (0.086) |
| 9 | Pride & Prejudice | elizabeth (0.232), darcy (0.143), bennet (0.114), bingley (0.103), jane (0.094), lady (0.069), wickham (0.067), collins (0.064), lydia (0.059), illustration (0.056) |

**Analysis:**

The LDA model did a really good job of discovering topics that align with specific books and themes. Out of the 10 topics, I can clearly identify:

**Book-specific topics (7 topics):**
- Topic 0: "The Invisible Man" (H.G. Wells) - Mystery/horror elements with words like hall, stranger, door
- Topic 1: "Emma" (Jane Austen) - Specific characters from this novel
- Topic 4: "Sense & Sensibility" (Jane Austen) - Characters Elinor and Marianne
- Topic 5: "Sherlock Holmes" - Detective stories
- Topic 6: Jules Verne sea adventures - Combines "Twenty Thousand Leagues" (Nemo, submarine) and "Around the World" (Fogg)
- Topic 7: "The Invisible Man" (H.G. Wells) - Science fiction elements
- Topic 9: "Pride & Prejudice" (Jane Austen) - Elizabeth, Darcy, Bennet family

**Thematic topics (2-3 topics):**
- Topic 2: General narrative language used across all genres (came, went, saw, seemed)
- Topic 3: Female-focused romance narratives (miss, emma, anne)
- Topic 8: Romance relationships (though some words like "stain" and "band" are confusing - this might be a weaker topic)

What's really cool is that LDA discovered "The Invisible Man" has both mystery elements (Topic 0) and science fiction elements (Topic 7), showing it bridges genres. The model also separated different Jane Austen novels into distinct topics even though they're all Romance, which shows the algorithm is sensitive to author-specific vocabulary and character names.

Topic 2 is interesting because it represents common storytelling language that appears across all genres. This is useful because it shows what vocabulary is shared versus what's distinctive.

### 3.3 Topic Distribution by Genre

**Top 5 Topics per Genre (Average Distribution)**

| Genre | Topic 1 | Prob | Topic 2 | Prob | Topic 3 | Prob | Topic 4 | Prob | Topic 5 | Prob |
|-------|---------|------|---------|------|---------|------|---------|------|---------|------|
| Romance | Sense & Sensibility | 0.4957 | Female Characters | 0.3525 | Pride & Prejudice | 0.1186 | Sherlock Holmes | 0.0213 | Emma Romance | 0.0044 |
| Science Fiction/Fantasy | Sea Adventure | 0.6742 | Sherlock Holmes | 0.1262 | General Narrative | 0.0768 | Invisible Man Mystery | 0.0526 | Invisible Man SciFi | 0.0457 |
| Mystery | Sherlock Holmes | 0.9350 | Sense & Sensibility | 0.0234 | General Narrative | 0.0174 | Sea Adventure | 0.0138 | Female Characters | 0.0069 |

**Figure: See uploaded image (topic_distribution_by_genre.png)**

**What the numbers show:**

The topic-genre relationships are super clear:

**Romance:** Documents in this genre are dominated by the Jane Austen topics - "Sense & Sensibility" (49.57%), "Female Characters" (35.25%), and "Pride & Prejudice" (11.86%) together make up 96% of the distribution. Interestingly, "Emma Romance" only shows up with 0.44% even though Emma is one of the five books. This might be because Emma-specific language is captured in the more general "Female Characters" topic. The tiny presence of "Sherlock Holmes" (2.13%) is probably just noise or general narrative overlap.

**Science Fiction/Fantasy:** The "Sea Adventure" topic completely dominates at 67.42%, which makes sense since 3 of the 5 books in this genre are Jules Verne sea adventures (Twenty Thousand Leagues, Around the World). The presence of "Sherlock Holmes" at 12.62% is kind of weird and probably represents the detective-like problem-solving in some sci-fi stories. The two "Invisible Man" topics (Mystery and SciFi) together only make up about 10%, even though The Invisible Man is in this genre - this is likely because it's a much shorter book compared to the long Jules Verne novels.

**Mystery:** This is the cleanest result - "Sherlock Holmes" accounts for 93.50% of the topic distribution! The Sherlock Holmes stories are so distinctive and consistent that they form an almost pure topic cluster. The tiny amounts of other topics (2-3%) are basically just noise.

One surprising finding is that "Sherlock Holmes" appears as a secondary topic in Science Fiction/Fantasy (12.62%). Looking back at the books, this might be because some of H.G. Wells' stories involve investigation and mystery-solving similar to detective stories, or it could just be cross-contamination from the general narrative vocabulary that both genres share.

### 3.4 Experimental Results

**Impact of Different Preprocessing Configurations**

| Configuration | Description | Vocab Size | Key Changes in Results |
|---------------|-------------|------------|------------------------|
| Baseline (Config 1) | Count BOW, no lemmatization | 5000 | Standard baseline - character names dominate |
| Config 2 | Count BOW, with lemmatization | 5000 | Minimal changes - same top words, similar topics |
| Config 3 | Binary BOW, no lemmatization | 5000 | Some ranking changes in LLR, emphasizes rare distinctive words |

**Key findings:**

**Lemmatization (Config 2):**
I was honestly surprised that adding lemmatization barely changed anything. The vocabulary size stayed at 5000 (because of the max_features limit), and the top 10 distinctive words for each genre were almost identical. The only minor differences I noticed were that some verb forms got consolidated (like "seemed" and "seems" became "seem"), but since the top words were mostly proper names anyway, lemmatization didn't affect them.

This suggests that for this particular corpus of classic literature, lemmatization isn't very important. The distinctive features are character names and specific nouns rather than verbs that would benefit from lemmatization.

**Binary BOW (Config 3):**
The binary representation (presence/absence instead of counts) showed more interesting changes. The top words shifted slightly:
- For Mystery: Hopkins and other secondary characters moved up because even though they appear less frequently than Holmes, they appear in many documents
- For Romance: Words like "sisters," "daughters," "civility" entered the top 10, replacing some character names. These are words that appear in many different Austen novels but aren't necessarily used frequently
- For Science Fiction/Fantasy: Character names still dominated but "submarine," "hull," "fathoms" got more emphasis

The binary representation seems to highlight vocabulary diversity (what words appear across many documents) rather than frequency (what words appear many times). For this analysis, I think the count-based approach gave more interpretable results, but binary could be useful if I wanted to de-emphasize characters who are mentioned constantly in a few chapters versus characters who appear throughout many chapters.

**Overall conclusion:** The baseline configuration (count-based BOW without lemmatization) produced the clearest and most interpretable results for this dataset.

---

## 4. Discussion

### 4.1 Insights About the Dataset

This corpus analysis revealed really clear patterns that distinguish the three literary genres, and it was cool to see how well computational methods can capture what we intuitively know about these books.

Romance novels, specifically Jane Austen's works, are completely defined by their characters. The most distinctive words are almost entirely character names - Emma, Elinor, Marianne, Anne, Elizabeth, Darcy, Bennet. This makes perfect sense when you think about Austen's writing style: her novels are deeply character-driven, focused on social relationships and courtship. Each novel has a distinct heroine and supporting cast whose names appear hundreds of times throughout the book. What's interesting is that thematic words related to marriage, love, or society didn't show up in the top 10 distinctive words - the character names were so overwhelmingly frequent that they dominated the statistics. This tells us that Austen's storytelling is through character development and dialogue rather than abstract discussion of themes.

Science fiction and fantasy showed a similar but slightly different pattern. Character names like Fogg, Passepartout, Nemo, and Conseil were highly distinctive, but we also see genre-specific vocabulary like "submarine," "captain," "sea," and "land." This reflects the nature of adventure literature - the characters are important, but so is the setting and the physical journey. Jules Verne's novels are about exploration and discovery, and the vocabulary reflects both who's exploring (the characters) and what they're exploring (underwater worlds, global travel). The presence of action-oriented language differentiates this genre from Romance, which is more focused on interior character development.

The Mystery genre, represented entirely by Sherlock Holmes stories, showed the strongest genre signal of all three. Not only were the distinctive words dominated by Holmes, Watson, and other recurring characters, but the topic modeling showed that 93% of Mystery documents belonged to a single "Sherlock Holmes" topic. This extreme clustering happened because Arthur Conan Doyle used the same characters across all his stories, creating a very consistent vocabulary. The Sherlock Holmes stories are also formulaic in a good way - they follow similar narrative structures (investigation, deduction, revelation) which probably reinforced the clustering.

One unexpected finding was how well LDA separated individual books within the same genre. Even though I labeled five Jane Austen novels as simply "Romance," the topic model discovered separate topics for "Pride & Prejudice," "Sense & Sensibility," and "Emma." This shows that even within the same genre and author, different novels have distinctive vocabularies based on their unique characters and settings. It makes me wonder if LDA could be used for authorship attribution or book identification even within a single author's works.

### 4.2 Personal Lessons Learned

**What I Actually Did vs. What I Learned**

I need to be honest about my process here. I used AI assistance to generate the initial code framework because I wasn't confident implementing everything from scratch. However, I spent a lot of time running the code, debugging errors, and most importantly, experimenting with different parameters to understand what was actually happening.

**The Stopword Removal Experiment**

The biggest learning moment came when I tested what happens without stopword removal. I modified the TextPreprocessor to set `remove_stopwords=False` just to see what would break. The results were a complete disaster - my topics became totally useless, dominated by words like "her" (36.6%), "she" (25.8%), "their", "any", and other pronouns that appear everywhere.

Looking at the topic output table, I saw that Topic 1, which should've captured Emma's story, just had generic words: "her", "she", "their", "your", "such". Topic 7 was supposed to be sea adventures but showed "her", "she", "their", "much" instead of "captain", "nemo", "submarine". Every single topic was ruined by these common words overwhelming everything else.

This wasn't just a small difference - it completely destroyed the analysis. When I switched back to `remove_stopwords=True`, the topics immediately became readable with actual character names and genre-specific vocabulary. This taught me that preprocessing isn't optional - it's what makes the patterns visible in the first place.

**Understanding Why LDA Worked So Well**

When I looked at my topic distribution graph, I was genuinely shocked to see that Mystery documents showed 93.5% clustering in a single topic (Topic 5 - Sherlock Holmes). That's an insanely high concentration. At first I thought I'd made a mistake in my code, but after checking everything, I realized it's just because all 5 Mystery books are Sherlock Holmes stories with the exact same characters appearing over and over: Holmes, Watson, Lestrade, Moriarty.

Compare that to Romance, where the documents spread across multiple topics - Sense & Sensibility (49.57%), Female Characters (35.25%), Pride & Prejudice (11.86%). This makes sense because even though they're all Jane Austen novels, each book has different character names. "Emma" characters don't appear in "Pride & Prejudice" chapters, so they form separate topics.

This taught me that LDA doesn't just find "genres" - it finds vocabulary patterns. Since Sherlock Holmes reuses the same character vocabulary across all stories, they cluster together. But Jane Austen's different novels have different character vocabularies, so they separate. The algorithm doesn't know anything about genres or authors - it's just finding statistical patterns in word co-occurrences.

**The Document Splitting Problem I Didn't Anticipate**

Looking at my dataset statistics, Mystery has 235 documents averaging only 1,540 words each, while Romance has 221 documents averaging 2,551 words. This happened because my chapter-splitting regex worked really well for the Sherlock Holmes stories (they have very clear "CHAPTER I", "CHAPTER II" formatting), but it struggled with some of the Jules Verne books.

When books didn't have clear chapter markers, my code fell back to splitting by ~3000 characters (line 193-209 in my notebook), which sometimes broke mid-sentence or mid-paragraph. This created some weird outliers - I've got documents ranging from 81 words to over 100,000 words. The massive standard deviations in my stats table (6,621 for Sci-Fi, 6,924 for Mystery) are evidence of this inconsistency.

If I did this again, I'd probably just split everything by a fixed number of paragraphs instead of trying to be smart about chapters. Or I'd spend more time manually checking each book's structure before writing the splitting code.

**Things That Surprised Me**

The lemmatization experiment (Config 2) barely changed anything, which I didn't expect. I thought converting "running" → "run" and "better" → "good" would make a big difference, but the vocab size stayed at 5000 and the top distinctive words were almost identical. I think this is because the most distinctive words were proper names (Holmes, Watson, Emma, Darcy), which don't get lemmatized anyway.

I also didn't anticipate that "The Invisible Man" would split across two different topics - one for the mystery/investigation aspect (Topic 0: hall, stranger, door, bunting) and one for the sci-fi aspect (Topic 7: kemp, invisible, marvel, voice). I'd always thought of it as purely a sci-fi novel, but LDA found that it has significant mystery elements too. That's actually a pretty cool finding that I wouldn't have noticed just from reading the book.

**What I Wish I'd Done Differently**

Honestly, I wish I'd started this project earlier and written more of the code myself instead of relying on AI to generate the framework. I understand what the code does now, and I can explain every function and parameter, but I didn't have the experience of struggling through implementation errors or figuring out how to structure the preprocessing pipeline from scratch.

I also should've spent more time on the document splitting phase. Some of my "documents" are individual short stories (from "Adventures of Sherlock Holmes") while others are entire books that didn't split properly. This inconsistency probably affected my results, even though the overall patterns still came through clearly.

For future projects, I'd want to try this with modern fiction to see if the same patterns hold, or with multiple authors per genre to see if LDA can distinguish authorship within genre. I'd also be curious to track topic distributions across sequential chapters within a single book - do topics change as the story progresses, or does each book stick to a consistent topic throughout?

**Technical Challenges I Encountered**

The hardest part was dealing with inconsistent text structure across different books. Not all Project Gutenberg books use the same formatting for chapters. Some use "CHAPTER I", others use "Chapter 1", and some don't have clear chapter markers at all. I had to implement fallback logic that splits by paragraph chunks when regex patterns fail. This worked okay but left me with some extremely long "chapters" that were really entire books.

Another challenge was deciding how to label the discovered topics. LDA gives you word distributions, but you have to assign meaningful names yourself. For some topics this was obvious (Topic 9 is clearly Pride & Prejudice with elizabeth, darcy, bennet), but others were harder. Topic 8 had words like "stain," "band," "system" which didn't obviously fit together. I labeled it "Romance Relationships" based on the character names, but I'm not fully confident that's the right interpretation.

**Limitations of This Analysis**

The biggest limitation is that this analysis only captures surface-level patterns (word frequencies and co-occurrences). It doesn't understand grammar, syntax, narrative structure, or meaning. For example, the LLR analysis found that "moor" is distinctive to Mystery, but it doesn't know that this is because "The Hound of the Baskervilles" is set on a moor - it just knows the word appears frequently.

The bag-of-words assumption also throws away word order, which can be important for literary analysis. The difference between "Holmes said, 'Watson is right'" and "Watson said, 'Holmes is right'" disappears in BOW representation. For these classic novels where dialogue and tone are important, this is a real loss.

Finally, my dataset is quite small (only 15 books, only three genres) and focuses entirely on older classic literature. The patterns I found might not generalize to modern fiction or other types of text. The heavy emphasis on character names might be specific to 19th-century literature where characters are repeatedly referred to by name rather than pronouns.

---

## 5. Conclusion

This corpus analysis successfully demonstrated how fundamental NLP techniques can quantify and reveal patterns in literary texts. The Naïve Bayes log-likelihood ratio analysis identified genre-specific vocabulary that aligns perfectly with our intuitive understanding of these genres - Romance novels focus on character relationships (Emma, Darcy, Elizabeth), Science Fiction emphasizes adventure and exploration (Nemo, submarine, captain), and Mystery centers on detective work (Holmes, Watson, inspector).

The LDA topic modeling went beyond genre labels to discover individual book-specific topics, showing that even within the same genre and author, different novels have distinctive linguistic fingerprints. The model successfully separated "Pride & Prejudice," "Sense & Sensibility," and "Emma" into distinct topics despite all being Jane Austen romance novels, and it even identified that "The Invisible Man" contains both mystery and science fiction elements.

The experimentation phase revealed important insights about preprocessing choices. Stopword removal was essential for topic quality, while lemmatization had minimal impact on this particular corpus. The choice between count-based and binary bag-of-words representations affects which features are emphasized - counts highlight frequently used words, while binary highlights vocabulary diversity.

Overall, this assignment showed me that computational methods can complement traditional literary analysis by processing large amounts of text and revealing patterns that might not be obvious from reading individual books. While these methods don't replace human interpretation, they provide a quantitative foundation for understanding literary genres and can scale to analyze hundreds or thousands of books that would be impractical to read manually.
