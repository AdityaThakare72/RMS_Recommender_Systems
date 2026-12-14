# Unit 2: Collaborative Filtering

**Course:** Recommender System (MIT31PE03B), M.Tech. Artificial Intelligence and Data Science, Semester I, PCCoE Pune.

## Syllabus

User-based and item-based nearest neighbour recommendation, model-based and pre-processing-based approaches, and attacks on collaborative recommender systems.

**Course outcome:** Apply the techniques for collaborative filtering (CO2).

## What you will learn

- User-based CF with Pearson correlation
- Item-based CF with adjusted cosine
- Matrix factorisation, Slope One, association rules
- Pre-processing and scalability
- Shilling attacks (push and nuke) and defences

## Contents of this folder

| Folder | What it holds |
|---|---|
| [`slides/`](slides/) | The class presentation `Unit_02_Collaborative_Filtering.html`. Open it in any browser; use the left and right arrow keys to move between slides. |
| [`notes/`](notes/) | Study notes for the exam (PDF) with worked examples, and the question bank for this unit at the end. |
| [`code/`](code/) | The hands-on lab notebook `Unit_02_Lab.ipynb` and helper modules: `cf_lib.py`. |

## Lab outline

The notebook is "glass-box": each library call is opened up and its intermediate results are shown in small tables, then followed by parameter experiments.

1. Part 0: Setup
2. Part 1: The textbook table and Pearson by hand
3. Part 2: User-based prediction
4. Part 3: Item-based prediction
5. Part 4: A synthetic data set with a known answer
6. Part 5: User-based CF on the synthetic data
7. Part 6: Item-based CF on the synthetic data
8. Part 7: Latent factors
9. Part 8: Slope One
10. Part 9: Association rules
11. Part 10: Attacks on collaborative filtering
12. Part 11: An LLM explains a recommendation (Unit 1 Part 12)
13. Part 12: Exercises and checklist

## How to run the lab

```bash
# from the repository root
pip install -r requirements.txt
cd Unit_02_Collaborative_Filtering/code
jupyter notebook Unit_02_Lab.ipynb
```

Run the cells from top to bottom. The data are small and generated inside the notebook, so nothing needs to be downloaded.

The last parts of the notebook use an LLM through the Gemini API. This is optional: if no key is found, the notebook falls back to a built-in answer and still runs. To use it, copy `.env.example` to `.env` in the repository root and put your key in it.
