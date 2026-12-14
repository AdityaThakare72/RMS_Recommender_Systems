# Unit 4: Hybrid Approaches

**Course:** Recommender System (MIT31PE03B), M.Tech. Artificial Intelligence and Data Science, Semester I, PCCoE Pune.

## Syllabus

Opportunities for hybridization and the hybridization designs: monolithic (feature combination, feature augmentation), parallelized (weighted, switching, mixed) and pipelined (cascade, meta-level), with their limitations.

**Course outcome:** Analyze the hybrid approaches of recommendation systems (CO4).

## What you will learn

- Why hybridize: complementary strengths
- Feature combination and feature augmentation
- Weighted, switching and mixed hybrids
- Cascade and meta-level hybrids
- Limitations of hybridization

## Contents of this folder

| Folder | What it holds |
|---|---|
| [`slides/`](slides/) | The class presentation `Unit_04_Hybrid_Approaches.html`. Open it in any browser; use the left and right arrow keys to move between slides. |
| [`notes/`](notes/) | Study notes for the exam (PDF) with worked examples, and the question bank for this unit at the end. |
| [`code/`](code/) | The hands-on lab notebook `Unit_04_Lab.ipynb` and helper modules: `hy_lib.py`, `cb_lib.py`. |

## Lab outline

The notebook is "glass-box": each library call is opened up and its intermediate results are shown in small tables, then followed by parameter experiments.

1. Part 0: Setup
2. Part 1: The world
3. Part 2: Two single models and baselines
4. Part 3: Weighted hybrid on three toy films
5. Part 4: Weighted hybrid on the world
6. Part 5: Switching hybrid
7. Part 6: Mixed hybrid
8. Part 7: Cascade hybrid
9. Part 8: Feature augmentation
10. Part 9: Feature combination
11. Part 10: Meta-level hybrid
12. Part 11: The scorecard
13. Part 12: What hybrids cost
14. Part 13: An LLM explains a hybrid pick
15. Part 14: Exercises and checklist

## How to run the lab

```bash
# from the repository root
pip install -r requirements.txt
cd Unit_04_Hybrid_Approaches/code
jupyter notebook Unit_04_Lab.ipynb
```

Run the cells from top to bottom. The data are small and generated inside the notebook, so nothing needs to be downloaded.

The last parts of the notebook use an LLM through the Gemini API. This is optional: if no key is found, the notebook falls back to a built-in answer and still runs. To use it, copy `.env.example` to `.env` in the repository root and put your key in it.
