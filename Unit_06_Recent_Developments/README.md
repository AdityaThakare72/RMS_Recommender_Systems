# Unit 6: Recent Developments of Recommender Systems

**Course:** Recommender System (MIT31PE03B), M.Tech. Artificial Intelligence and Data Science, Semester I, PCCoE Pune.

## Syllabus

Recommender systems and communities; communities, collaboration and personalized web search; social tagging recommender systems; trust and recommendations; group recommender systems.

**Course outcome:** Identify the recent developments of recommender systems (CO6).

## What you will learn

- Communities and collaboration
- Personalized web search
- Social tagging recommenders
- Trust and trust propagation
- Group recommendation and aggregation strategies

## Contents of this folder

| Folder | What it holds |
|---|---|
| [`slides/`](slides/) | The class presentation `Unit_06_Recent_Developments.html`. Open it in any browser; use the left and right arrow keys to move between slides. |
| [`notes/`](notes/) | Study notes for the exam (PDF) with worked examples, and the question bank for this unit at the end. |
| [`code/`](code/) | The hands-on lab notebook `Unit_06_Lab.ipynb` and helper modules: `comm_lib.py`. |

## Lab outline

The notebook is "glass-box": each library call is opened up and its intermediate results are shown in small tables, then followed by parameter experiments.

1. Part 0: Setup
2. Part 1: The world
3. Part 2: Communities and collaboration
4. Part 3: Personalized web search
5. Part 4: Social tagging
6. Part 5: Trust and fake accounts
7. Part 6: Group recommendation
8. Part 7: Gemini reads the results
9. Part 8: Exercises

## How to run the lab

```bash
# from the repository root
pip install -r requirements.txt
cd Unit_06_Recent_Developments/code
jupyter notebook Unit_06_Lab.ipynb
```

Run the cells from top to bottom. The data are small and generated inside the notebook, so nothing needs to be downloaded.

The last parts of the notebook use an LLM through the Gemini API. This is optional: if no key is found, the notebook falls back to a built-in answer and still runs. To use it, copy `.env.example` to `.env` in the repository root and put your key in it.
