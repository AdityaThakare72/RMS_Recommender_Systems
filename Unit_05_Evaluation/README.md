# Unit 5: Evaluation

**Course:** Recommender System (MIT31PE03B), M.Tech. Artificial Intelligence and Data Science, Semester I, PCCoE Pune.

## Syllabus

General properties of evaluation research, evaluation designs, evaluation on historical datasets, error metrics, decision-support metrics and user-centred metrics.

**Course outcome:** Evaluate the recommendation system to provide quality recommendation (CO5).

## What you will learn

- Properties and designs: offline, user study, online A/B
- Splits, leakage and pitfalls of historical data
- MAE and RMSE
- Precision, recall, F1, NDCG, MRR, MAP, AUC
- Coverage, diversity, novelty, serendipity

## Contents of this folder

| Folder | What it holds |
|---|---|
| [`slides/`](slides/) | The class presentation `Unit_05_Evaluation.html`. Open it in any browser; use the left and right arrow keys to move between slides. |
| [`notes/`](notes/) | Study notes for the exam (PDF) with worked examples, and the question bank for this unit at the end. |
| [`code/`](code/) | The hands-on lab notebook `Unit_05_Lab.ipynb` and helper modules: `ev_lib.py`. |

## Lab outline

The notebook is "glass-box": each library call is opened up and its intermediate results are shown in small tables, then followed by parameter experiments.

1. Part 0: Setup
2. Part 1: The log
3. Part 2: Splitting the log
4. Part 3: Error metrics
5. Part 4: Decision-support metrics
6. Part 5: User-centered metrics
7. Part 6: An A/B test
8. Part 7: Data leakage
9. Part 8: Gemini reads the dashboard
10. Part 9: Exercises and checklist

## How to run the lab

```bash
# from the repository root
pip install -r requirements.txt
cd Unit_05_Evaluation/code
jupyter notebook Unit_05_Lab.ipynb
```

Run the cells from top to bottom. The data are small and generated inside the notebook, so nothing needs to be downloaded.

The last parts of the notebook use an LLM through the Gemini API. This is optional: if no key is found, the notebook falls back to a built-in answer and still runs. To use it, copy `.env.example` to `.env` in the repository root and put your key in it.
