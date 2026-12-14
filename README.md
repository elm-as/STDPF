<div align="center">

# STDPF - Student Performance: Zero-Grade Audit, Staged Early Warning and Tutoring Capacity
### 1,044 Enrolments in Mathematics and Portuguese, 662 Students, Logistic Regression vs LightGBM at Enrolment, After Period 1 and After Period 2, Student-Grouped Validation

<br/>

![Data](https://img.shields.io/badge/Data-UCI%20Student%20Performance-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Logistic%20%7C%20LightGBM-0F766E?style=flat-square)
![AUC](https://img.shields.io/badge/AUC%20at%20enrolment-0.77-B45309?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**Which students will fail the year, and how early can a school know? Published models on this dataset often use the period grades and report near-perfect scores. This project separates what is known at enrolment from what is known after each grading period, groups students who appear in both subjects, and turns scores into the share of failing students a limited tutoring budget can reach.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>0.77 → 0.93 → 0.96</h2><sub>AUC at enrolment, after period 1, after period 2</sub></td>
<td align="center"><h2>45%</h2><sub>failing students reached by tutoring the riskiest 20% at enrolment</sub></td>
<td align="center"><h2>66%</h2><sub>same budget after period 1</sub></td>
<td align="center"><h2>53</h2><sub>final grades of 0, all with 0 absences</sub></td>
<td align="center"><h2>366</h2><sub>students enrolled in both subjects</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary & Audit](#data-dictionary--audit)
6. [Models & Hyperparameters](#models--hyperparameters)
7. [Mathematical Formulation](#mathematical-formulation)
8. [Results](#results)
9. [Visual Evidence](#visual-evidence)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [Author](#author)

---

## Problem & Protocol

The **UCI Student Performance** dataset (id 320, Cortez & Silva, 2008) describes students of two Portuguese secondary schools in 2005-2006: background, family, habits, absences, and grades for three periods (G1, G2, final G3, out of 20) in mathematics (395 enrolments) and Portuguese (649). A grade below 10 is a fail.

- **Audit first.** Explain the final grades of 0 and find students present in both files (the authors' own 13-attribute matching key).
- **Three information stages.** At enrolment: background only. After period 1: + G1 and absences. After period 2: + G1, G2 and absences. Absences cover the whole year, so they are left out at enrolment and give the later stages a small advantage.
- **Two protocols.** Stratified 5-fold over rows vs stratified 5-fold grouped by student, so the math and Portuguese records of one student never sit on both sides. Each repeated 5 times.
- **Models.** L2 logistic regression and LightGBM, both subjects pooled with a subject flag.
- **Capacity.** If the school can tutor only the riskiest x% of enrolments, what share of the failing students does it reach?

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Zero-Grade Audit** | Cross-check of G3 = 0 with absences and G2 | All 53 zeros have 0 absences and 33 had a positive G2: missing final exam, not a real score of 0 |
| **Student Groups** | 13-attribute key across both files | 744 enrolments belong to 366 students in both subjects |
| **Staged Features** | Separate feature sets per stage | Measures what early warning is possible, not what G2 already says |
| **Grouped Validation** | `StratifiedGroupKFold`, 5 repeats | Shows the cross-subject leak is small here (LightGBM 0.783 → 0.771) |
| **Capacity Curves** | Recall among the top x% of risk | Converts AUC into a tutoring decision |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Models** | `scikit-learn` (`LogisticRegression`, `StratifiedKFold`, `StratifiedGroupKFold`, metrics), `lightgbm` |
| **Visualization** | `matplotlib` (300 DPI PNG) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (10 tests: schema, cross-subject groups, zero grades, stage features, grouped splits, capacity recall, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["student-mat.csv + student-por.csv (1,044 rows)"] --> B["Audit: zero grades, absences, cross-file students"]
    B --> C["662 student groups, failed = G3 < 10"]
    C --> D["At enrolment: background"]
    C --> E["After period 1: + G1, absences"]
    C --> F["After period 2: + G1, G2, absences"]
    D --> G["Logistic regression and LightGBM"]
    E --> G
    F --> G
    G --> H["Row folds vs student-grouped folds, 5 repeats"]
    H --> I["AUC, PR-AUC, recall at capacity"]

    style B fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style D fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style F fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
```

### Information Timeline

```mermaid
sequenceDiagram
    autonumber
    participant S as School
    participant M as Model
    S->>M: Enrolment: family, past failures, study time, goals
    M-->>S: Early risk list (AUC 0.77)
    S->>M: Period 1 grade
    M-->>S: Updated list (AUC 0.93)
    S->>M: Period 2 grade
    M-->>S: Late list (AUC 0.96), little time left to act
```

---

## Data Dictionary & Audit

| Group | Columns |
|---|---|
| School and person | `school` (GP or MS), `sex`, `age`, `address` (urban or rural) |
| Family | `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `guardian`, `famsup`, `famrel` |
| Schooling | `reason`, `traveltime`, `studytime`, `failures` (past), `schoolsup`, `paid`, `activities`, `nursery`, `higher` (wants higher education) |
| Habits | `internet`, `romantic`, `freetime`, `goout`, `Dalc`, `Walc`, `health` |
| During the year | `absences`, `G1`, `G2`, `G3` |

| Check | Count | Action |
|---|---:|---|
| Mathematics: final grade 0 | 38 | kept as a fail (no final exam) |
| Portuguese: final grade 0 | 15 | kept as a fail |
| Final grade 0 with absences above 0 | 0 | every 0 has 0 absences |
| Final grade 0 with a period-2 grade above 0 | 33 | dropped out after period 2 |
| Enrolments of students in both subjects | 744 | grouped |
| Rows whose matching key is not unique in its subject | 31 | grouped together (conservative) |

---

## Models & Hyperparameters

| Model | Settings |
|---|---|
| Logistic regression | Standardized inputs, L2, `C = 0.3` |
| LightGBM | 300 trees, learning rate 0.03, 15 leaves, min 20 rows per leaf, 80% subsampling |

---

## Mathematical Formulation

Failure probability at stage $s$ with information $x_i^{(s)}$:

$$P(\text{fail}_i = 1 \mid x_i^{(s)}) = \sigma\left(\beta_0 + x_i^{(s)\top}\beta\right), \qquad x^{(1)} \subset x^{(2)} \subset x^{(3)}$$

Recall at capacity $q$: $R(q) = \frac{\sum_i \text{fail}_i \, \mathbb{1}[\text{rank}(\hat p_i) \le qn]}{\sum_i \text{fail}_i}$, bounded above by $\min(1, q/\bar y)$ with $\bar y = 22\%$.

---

## Results

Mean AUC over 5 repeats of 5-fold (standard deviation 0.001-0.007):

| Stage | Model | Row folds | Student-grouped folds | PR-AUC (grouped) |
|---|---|---:|---:|---:|
| At enrolment | Logistic | 0.766 | 0.766 | 0.493 |
| At enrolment | LightGBM | 0.783 | 0.771 | 0.496 |
| After period 1 | Logistic | 0.930 | **0.930** | 0.774 |
| After period 1 | LightGBM | 0.930 | 0.927 | 0.761 |
| After period 2 | Logistic | 0.966 | 0.964 | 0.897 |
| After period 2 | LightGBM | 0.967 | **0.964** | 0.900 |

Share of failing students reached (grouped protocol, logistic regression):

| Capacity | 10% | 20% | 30% | 40% | 50% |
|---|---:|---:|---:|---:|---:|
| At enrolment | 26.9% | 44.9% | 58.5% | 69.9% | 80.1% |
| After period 1 | 39.0% | 66.0% | 84.3% | 95.1% | 98.5% |
| After period 2 | 44.0% | 75.9% | 91.4% | 97.8% | 99.4% |

- **The grades do the work.** Adding G1 lifts AUC from 0.77 to 0.93; G2 to 0.96. Scores reported "with G1 and G2" describe a late detector, not an early warning.
- **At enrolment, the signal is real but limited.** The strongest risk factors are mathematics (vs Portuguese), past failures, the smaller MS school, not wanting higher education, and going out often.
- **The model choice barely matters.** Logistic regression equals LightGBM at every stage once students are grouped.
- **The cross-subject leak is small** here (at most 0.012 AUC for LightGBM), but grouping costs nothing and removes it.
- **Period 1 is the practical moment.** With a budget for 20% of students, the school reaches 45% of future fails at enrolment and 66% after period 1, with two thirds of the year still ahead.

---

## Visual Evidence

<p align="center"><img src="images/stdpf_auc_by_stage.png" width="80%"/></p>
<p align="center"><img src="images/stdpf_recall_at_capacity.png" width="80%"/></p>
<p align="center"><img src="images/stdpf_enrolment_drivers.png" width="75%"/></p>

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py  (about 1 minute)
python -m pytest -q             # 10 tests
jupyter notebook notebooks/stdpf_student_failure_study.ipynb
```

The raw files are included in `data/raw/` (UCI, CC BY 4.0).

---

## Project Structure

```text
STDPF/
├── main.py
├── data/raw/student-{mat,por}.csv
├── src/
│   ├── core/                               # frozen config, contracts
│   ├── ingestion/student_loader.py         # schema, pooling, student groups, audit
│   ├── features/student_features.py        # background and stage features
│   ├── modeling/failure_models.py          # logistic, LightGBM, row and grouped folds, drivers
│   ├── evaluation/failure_evaluation.py    # AUC, PR-AUC, recall at capacity
│   └── visualization/stdpf_static_figures.py
├── notebooks/stdpf_student_failure_study.ipynb
├── tests/
└── images/
```

---

## Scientific Conclusion

Failing the year can be predicted well once the first grade is known (AUC 0.93) and very well after the second (0.96), but at enrolment, when intervention would be cheapest, background alone gives an AUC of 0.77 and a 20% tutoring budget reaches less than half of the students who will fail. The data also need care: final grades of 0 are missing exams, not scores, and half of the enrolments belong to students who appear in both subjects. The useful system is staged: a coarse list at enrolment, refreshed after period 1.

---

## Roadmap

- Separate "did not sit the exam" (G3 = 0) from "sat and failed" as two outcomes.
- Calibrated probabilities and cost-weighted capacity for tutoring vs counselling.
- Fairness check by school, sex and address before any operational use.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Cortez, P. & Silva, A. (2008). *Using data mining to predict secondary school student performance*. FUBUTEC 2008. UCI Machine Learning Repository, Student Performance (id 320), CC BY 4.0.
