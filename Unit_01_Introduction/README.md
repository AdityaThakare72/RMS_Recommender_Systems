# Unit 1: Introduction

**Course:** Recommender System (MIT31PE03B), M.Tech. Artificial Intelligence and Data Science, Semester I, PCCoE Pune.

## Syllabus

Overview of information retrieval, retrieval models, relevance feedback, user profiles, understanding ratings, matrix operations, recommender system functions, variance-covariance matrix, applications, and issues.

**Course outcome:** Explain the concept of information retrieval and recommender systems (CO1).

## What you will learn

- Information retrieval pipeline and inverted index
- Boolean, vector space (TF-IDF, cosine) and probabilistic models
- Relevance feedback and the Rocchio update
- User profiles, explicit and implicit signals
- Ratings, bias, mean-centring, sparsity
- Matrix operations and the variance-covariance matrix
- Functions, applications and issues (cold start, popularity bias, filter bubble)

## Contents of this folder

| Folder | What it holds |
|---|---|
| [`slides/`](slides/) | The class presentation `Unit_01_Introduction_to_RecSys.html`. Open it in any browser; use the left and right arrow keys to move between slides. |
| [`notes/`](notes/) | Study notes for the exam (PDF) with worked examples, and the question bank for this unit at the end. |
| [`code/`](code/) | The hands-on lab notebook `Unit_01_Lab.ipynb`. |

## Lab outline

The notebook is "glass-box": each library call is opened up and its intermediate results are shown in small tables, then followed by parameter experiments.

1. Part 0: Setup
2. Part 1: A small corpus
3. Part 2: Counting words with `CountVectorizer`
4. Part 3: TF-IDF, first by hand, then with `TfidfVectorizer`
5. Part 4: Parameter experiments
6. Part 5: Ranking with cosine similarity
7. Part 6: Relevance feedback with Rocchio
8. Part 7: Building a user profile
9. Part 8: The rating matrix
10. Part 9: Matrix operations
11. Part 10: SVD with `TruncatedSVD`
12. Part 11: Variance-covariance matrix
13. Part 12: Using an LLM to fix vocabulary mismatch
14. Part 13: Exercises and checklist

## How to run the lab

```bash
# from the repository root
pip install -r requirements.txt
cd Unit_01_Introduction/code
jupyter notebook Unit_01_Lab.ipynb
```

Run the cells from top to bottom. The data are small and generated inside the notebook, so nothing needs to be downloaded.

The last parts of the notebook use an LLM through the Gemini API. This is optional: if no key is found, the notebook falls back to a built-in answer and still runs. To use it, copy `.env.example` to `.env` in the repository root and put your key in it.
