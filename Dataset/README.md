# Dataset

This folder has information about the dataset I used for the corpus analysis.

---

## Dataset Overview

**Source:** Project Gutenberg (https://www.gutenberg.org/)  
**Type:** Classic literature  
**Language:** English  
**Total Books:** 15  
**Total Documents:** 571 chapters  
**Genres:** 3 (Romance, Science Fiction/Fantasy, Mystery)

---

## Books by Genre

### Romance (5 books - Jane Austen)
- Pride and Prejudice (ID: 1342)
- Emma (ID: 158)
- Sense and Sensibility (ID: 161)
- Persuasion (ID: 105)
- Northanger Abbey (ID: 121)

### Science Fiction/Fantasy (5 books)
- The Time Machine by H.G. Wells (ID: 35)
- The War of the Worlds by H.G. Wells (ID: 36)
- The Island of Doctor Moreau by H.G. Wells (ID: 5230)
- Twenty Thousand Leagues Under the Sea by Jules Verne (ID: 164)
- Around the World in 80 Days by Jules Verne (ID: 103)

### Mystery (5 books - Sherlock Holmes by Arthur Conan Doyle)
- The Adventures of Sherlock Holmes (ID: 1661)
- The Hound of the Baskervilles (ID: 2097)
- A Study in Scarlet (ID: 244)
- The Sign of the Four (ID: 108)
- The Valley of Fear (ID: 2852)

---

## Dataset Statistics

| Genre | Number of Documents | Avg Words per Document |
|-------|---------------------|------------------------|
| Romance | 221 | 2,551 |
| Science Fiction/Fantasy | 115 | 2,679 |
| Mystery | 235 | 1,540 |
| **Total** | **571** | **2,132** |

---

## How I Created the Documents

Each **chapter** was treated as a separate **document**. 

I split the books using:
- Regex patterns to find chapter markers (like "CHAPTER I", "Chapter 1", etc.)
- For books without clear chapters, I fell back to splitting into ~3000 character chunks
- Filtered out any segments shorter than 500 characters to avoid fragments

This gave me way more than the required 100 documents per category. Most chapters ended up being 1000-3000 words, which worked well for the analysis.

**Note:** Some books split better than others. Jane Austen novels split nicely into 20-60 chapters each. But some books like "The Time Machine" and "The War of the Worlds" didn't have clear chapter markers, so they got treated as single documents. "The Sign of the Four" split into 193 tiny chapters for some reason - probably because of how the text was formatted in Project Gutenberg.

---

## Files in This Folder

**books_metadata.csv** - List of all 15 books with their genre, Project Gutenberg ID, title, and author

---

## How I Collected the Data

All books were downloaded programmatically from Project Gutenberg on February 8, 2026 using Python's `requests` library. I added 1-second delays between downloads to be respectful to their servers - seemed like the polite thing to do. All 15 books downloaded successfully on the first try.

---

## Copyright & Licensing

All texts used in this project are in the **public domain** (published before 1928). They were obtained from Project Gutenberg, which provides free access to public domain literature.

I'm not including the raw book text files in this repository to respect Project Gutenberg's terms of use. The analysis uses only the processed data (word counts, statistics, topics, etc.).
