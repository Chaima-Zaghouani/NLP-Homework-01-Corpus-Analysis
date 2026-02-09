# Dataset

This folder contains information about the dataset I used for the corpus analysis.

---

## 📚 Dataset Overview

**Source:** Project Gutenberg (https://www.gutenberg.org/)  
**Type:** Classic literature  
**Language:** English  
**Total Books:** 15  
**Total Documents:** 571 chapters  
**Genres:** 3 (Romance, Science Fiction/Fantasy, Mystery)

---

## 📖 Books by Genre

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

## 📊 Dataset Statistics

| Genre | Number of Documents | Avg Words per Document |
|-------|---------------------|------------------------|
| Romance | 221 | 2,551 |
| Science Fiction/Fantasy | 115 | 2,679 |
| Mystery | 235 | 1,540 |
| **Total** | **571** | **2,132** |

---

## 📝 How Documents Were Created

Each **chapter** was treated as a separate **document**. 

I split the books using:
- Regex patterns to find chapter markers (e.g., "CHAPTER I", "Chapter 1")
- For books without clear chapters, I split into ~3000 character chunks
- Filtered out segments shorter than 500 characters

This gave me well above the required 100 documents per category, with each document containing enough text (typically 1000-3000 words) for meaningful analysis.

---

## 📂 Files in This Folder

**books_metadata.csv** - List of all 15 books with their genre, Project Gutenberg ID, title, and author

---

## 🔄 Data Collection

All books were downloaded programmatically from Project Gutenberg on February 8, 2026 using Python's `requests` library. I added 1-second delays between downloads to be respectful to their servers.

---

## ⚖️ Copyright & Licensing

All texts used in this project are in the **public domain** (published before 1928). They were obtained from Project Gutenberg, which provides free access to public domain literature.

No raw book files are included in this repository to respect Project Gutenberg's terms of use. The analysis uses only the processed data (word counts, statistics, topics).
