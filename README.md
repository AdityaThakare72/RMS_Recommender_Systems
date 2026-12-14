# Recommender System (MIT31PE03B)

Course material for **M.Tech. Artificial Intelligence and Data Science, Semester I**, PCCoE, Pune.

The course covers how recommender systems work, from information retrieval basics to collaborative, content-based and hybrid methods, how to evaluate them, and recent developments such as communities, trust and group recommendation. The full syllabus is in [`syllabus/`](syllabus/).

## Material by unit

| Unit | Slides | Study notes | Code | Details |
|---|---|---|---|---|
| Introduction | [Slides](Unit_01_Introduction/slides/Unit_01_Introduction_to_RecSys.html) | [Notes and question bank](Unit_01_Introduction/notes/Unit_01_Study_Notes_and_Question_Bank.pdf) | [Lab](Unit_01_Introduction/code/Unit_01_Lab.ipynb) | [Unit page](Unit_01_Introduction/README.md) |
| Collaborative Filtering | [Slides](Unit_02_Collaborative_Filtering/slides/Unit_02_Collaborative_Filtering.html) | [Notes and question bank](Unit_02_Collaborative_Filtering/notes/Unit_02_Study_Notes_and_Question_Bank.pdf) | [Lab](Unit_02_Collaborative_Filtering/code/Unit_02_Lab.ipynb) | [Unit page](Unit_02_Collaborative_Filtering/README.md) |
| Content-Based and Knowledge-Based Recommendation | [Slides](Unit_03_Content_Based_Recommendation/slides/Unit_03_Content_Based_Recommendation.html) | [Notes and question bank](Unit_03_Content_Based_Recommendation/notes/Unit_03_Study_Notes_and_Question_Bank.pdf) | [Lab](Unit_03_Content_Based_Recommendation/code/Unit_03_Lab.ipynb) | [Unit page](Unit_03_Content_Based_Recommendation/README.md) |
| Hybrid Approaches | [Slides](Unit_04_Hybrid_Approaches/slides/Unit_04_Hybrid_Approaches.html) | [Notes and question bank](Unit_04_Hybrid_Approaches/notes/Unit_04_Study_Notes_and_Question_Bank.pdf) | [Lab](Unit_04_Hybrid_Approaches/code/Unit_04_Lab.ipynb) | [Unit page](Unit_04_Hybrid_Approaches/README.md) |
| Evaluation | [Slides](Unit_05_Evaluation/slides/Unit_05_Evaluation.html) | [Notes and question bank](Unit_05_Evaluation/notes/Unit_05_Study_Notes_and_Question_Bank.pdf) | [Lab](Unit_05_Evaluation/code/Unit_05_Lab.ipynb) | [Unit page](Unit_05_Evaluation/README.md) |
| Recent Developments of Recommender Systems | [Slides](Unit_06_Recent_Developments/slides/Unit_06_Recent_Developments.html) | [Notes and question bank](Unit_06_Recent_Developments/notes/Unit_06_Study_Notes_and_Question_Bank.pdf) | [Lab](Unit_06_Recent_Developments/code/Unit_06_Lab.ipynb) | [Unit page](Unit_06_Recent_Developments/README.md) |

Every unit folder has the same layout:

```
Unit_0X_<Topic>/
  README.md   what the unit covers and how to run its lab
  slides/     the class presentation (HTML, opens in any browser)
  notes/      study notes with worked examples, and the question bank (PDF)
  code/       lab notebook and helper modules
```

## Viewing the slides

Download or clone the repository and open the `.html` file in a browser (the left and right arrow keys move between slides, and there is a fullscreen button). Each file is self-contained and needs no internet connection.

## Running the labs

You need Python 3.9 or newer.

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd Unit_01_Introduction/code
jupyter notebook Unit_01_Lab.ipynb
```

The labs use small data sets that are generated inside the notebooks, so no downloads are needed. A few cells call an LLM through the Gemini API. These are optional: without a key they fall back to a built-in answer. To enable them, copy `.env.example` to `.env` in the repository root and add your own key. The `.env` file is ignored by Git, so your key is never uploaded.

## Textbooks and references

1. Jannach D., Zanker M., Felfernig A., Friedrich G., *Recommender Systems: An Introduction*, Cambridge University Press (2011).
2. Ricci F., Rokach L., Shapira D., *Recommender Systems Handbook*, Springer (2016), 2nd ed.
3. Aggarwal C., *Recommender Systems: The Textbook*, [free chapters](https://charuaggarwal.net/Recommender-Systems.pdf).
4. Banik R., *Hands-On Recommendation Systems with Python*, Packt (2018).
