# Unit 3: Content-Based and Knowledge-Based Recommendation

**Course:** Recommender System (MIT31PE03B), M.Tech. Artificial Intelligence and Data Science, Semester I, PCCoE Pune.

## Syllabus

High-level architecture of content-based systems, content representation and similarity, similarity-based retrieval, classification algorithms, advantages and drawbacks, and knowledge-based recommendation (constraint-based and case-based).

**Course outcome:** Apply the techniques of content-based recommendation systems (CO3).

## What you will learn

- Content-based architecture
- Bag of words, TF-IDF and structured features
- Content similarity and user profiles
- Naive Bayes, k-NN, decision trees and linear classifiers
- Strengths and weaknesses
- Constraint-based and case-based recommenders

## Contents of this folder

| Folder | What it holds |
|---|---|
| [`slides/`](slides/) | The class presentation `Unit_03_Content_Based_Recommendation.html`. Open it in any browser; use the left and right arrow keys to move between slides. |
| [`notes/`](notes/) | Study notes for the exam (PDF) with worked examples, and the question bank for this unit at the end. |
| [`code/`](code/) | The hands-on lab notebook `Unit_03_Lab.ipynb` and helper modules: `cb_lib.py`. |

## Lab outline

The notebook is "glass-box": each library call is opened up and its intermediate results are shown in small tables, then followed by parameter experiments.

1. Part 0: Setup
2. Part 1: TF-IDF on three films
3. Part 2: Cosine similarity between films
4. Part 3: A profile from liked films
5. Part 4: The catalogue and the users
6. Part 5: Vectorising the catalogue
7. Part 6: Vectoriser experiments
8. Part 7: One user's profile, step by step
9. Part 8: Dislikes with Rocchio
10. Part 9: Classifiers, one small model per user
11. Part 10: Knowledge-based, constraints and repair
12. Part 11: Case-based similarity
13. Part 12: An LLM explains a recommendation (Unit 1 Part 12)
14. Part 13: Exercises and checklist

## How to run the lab

```bash
# from the repository root
pip install -r requirements.txt
cd Unit_03_Content_Based_Recommendation/code
jupyter notebook Unit_03_Lab.ipynb
```

Run the cells from top to bottom. The data are small and generated inside the notebook, so nothing needs to be downloaded.

The last parts of the notebook use an LLM through the Gemini API. This is optional: if no key is found, the notebook falls back to a built-in answer and still runs. To use it, copy `.env.example` to `.env` in the repository root and put your key in it.
