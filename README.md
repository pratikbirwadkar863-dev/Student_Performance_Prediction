# Student Performance Prediction

Predicts a student's **exam score (0–100)** from daily habits and background, using a
scikit-learn regression model served through an interactive **Streamlit** app.

| | |
|---|---|
| Dataset | 1,000 students → 909 after dropping rows with missing parental education |
| Inputs | 12 features: habits, wellbeing, background |
| Best model | Linear Regression, **RMSE 5.48**, **R² 0.889** on a held-out 20% test set |
| App | Score + grade, gauge / donut / radar / bar charts, personalised tips, light & dark theme |

## Project structure

```
Student_Performance_Prediction/
├── app/
│   └── app.py                    # Streamlit app
├── data/
│   └── student_habits_performance.csv
├── models/
│   └── best_student_performance_model.pkl
├── notebooks/
│   └── notebook.ipynb            # EDA, preprocessing, model training and selection
├── docs/
│   └── Student_Performance_Prediction.pptx   # project presentation
├── requirements.txt
├── setup.bat / setup.sh          # one-time environment setup
├── run.bat / run.sh              # start the app
└── README.md
```

## Quick start

Requires **Python 3.10+**.

**Windows**
1. Double-click `setup.bat` (creates `.venv` and installs everything). Run it once.
2. Double-click `run.bat`. The app opens at http://localhost:8501.

**macOS / Linux**
```bash
./setup.sh      # once
./run.sh
```

**Manual setup (any OS)**
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

To explore the analysis: activate the environment, run `jupyter notebook`, and open `notebooks/notebook.ipynb`.

## How the model was built

1. **Clean**: drop the 91 rows with missing `parental_education_level`.
2. **Encode**: ordinal maps (diet Poor/Fair/Good → 0/1/2, internet Poor/Average/Good → 0/1/2,
   parental education High School/Bachelor/Master → 0/1/2) and Yes/No → 1/0.
3. **Split**: 80/20 train–test (727 / 182 rows, `random_state=42`).
4. **Tune**: `GridSearchCV` (5-fold, scoring = negative MSE) over three regressors.
5. **Select**: lowest test RMSE wins, the model is refit on all data and saved with `joblib`.

| Model | RMSE | R² |
|---|---|---|
| **Linear Regression** | **5.48** | **0.889** |
| Random Forest (depth 15, 200 trees) | 5.68 | 0.881 |
| Decision Tree (depth 15) | 8.18 | 0.754 |

Strongest relationship in the data: study hours vs exam score (r = 0.82). The linear model's
learned effect is roughly **+9.6 marks per extra study hour** and **−2.6 marks per social-media hour**.

## Features used

`study_hours_per_day`, `social_media_hours`, `netflix_hours`, `attendance_percentage`,
`sleep_hours`, `exercise_frequency`, `mental_health_rating`, `part_time_job`, `diet_quality`,
`parental_education_level`, `internet_quality`, `extracurricular_participation`.
Target: `exam_score`. Not used: `student_id`, `age`, `gender`.

## App behaviour

- Predictions are clipped to 0–100 (a linear model can extrapolate outside the range).
- Grades: **A+** ≥ 85, **A** ≥ 70, **B** ≥ 50, otherwise **C**.
- Input check: study + social media + Netflix + sleep hours must not exceed 24.
- The footer quotes the model's typical error as about ±5.5 marks (the test RMSE).

## Troubleshooting

- **`ModuleNotFoundError: plotly`**: run `pip install -r requirements.txt` again (plotly is included here).
- **scikit-learn version warning when loading the model**: install the pinned version, `scikit-learn==1.9.1`.
- **`streamlit` not recognised**: activate the virtual environment first (`.venv\Scripts\activate`).
- **Model file not found**: make sure `models/best_student_performance_model.pkl` exists.

## Limitations

Small dataset (909 rows); the final model is refit on all data, so the reported metrics come from
the 80/20 split only; no regularisation was tried (Ridge is imported in the notebook but unused).
