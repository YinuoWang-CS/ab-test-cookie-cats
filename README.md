# Should Cookie Cats Move Its First Gate? An A/B Test on 90,188 Players

The mobile game *Cookie Cats* tested moving its first "gate" (a forced pause) from level 30 to level 40. This project checks the experiment setup, tests three metrics and makes a ship / don't-ship recommendation.

**Recommendation: keep the gate at level 30.** Moving it to level 40 lowers 7-day retention by 0.82 percentage points (19.02% → 18.20%, p = 0.002), about 820 fewer weekly players per 100,000 installs.

**Tools:** Python (pandas, NumPy, SciPy), Matplotlib, Jupyter

**Full analysis:** [notebooks/ab_test_cookie_cats.ipynb](notebooks/ab_test_cookie_cats.ipynb)

![Retention by version](figures/fig1_retention_rates.png)

## Results

| Metric | gate_30 (control) | gate_40 (treatment) | Difference (95% CI) | Holm-adjusted p |
| --- | --- | --- | --- | --- |
| **7-day retention** (decision metric) | 19.02% | 18.20% | −0.82 pp (−1.33 to −0.31) | **0.005** |
| 1-day retention | 44.82% | 44.23% | −0.59 pp (−1.24 to +0.06) | 0.10 |
| Game rounds, median | 17 | 16 | mean diff −1.26 to +1.35 | 0.10 |

![Bootstrap distribution of the 7-day retention difference](figures/fig2_bootstrap_retention7.png)

## Method

| Step | What and why |
| --- | --- |
| Data checks | No missing values or duplicate players; removed 1 player with 49,854 rounds in 14 days (a logging error) |
| Sample ratio mismatch | Chi-square test on group sizes: 49.6% vs 50.4%, **p = 0.009**. If the split was planned 50/50, assignment should be checked before acting |
| Power | Minimum detectable effect for 7-day retention: 0.74 pp (α = 0.05, power = 0.8) |
| Retention | Two-proportion z-test, confirmed with a 10,000-sample bootstrap |
| Game rounds | Heavily skewed, so Mann-Whitney U plus a bootstrap interval for the mean difference |
| Multiple metrics | Holm correction across the three tests |

The statistical functions are written step by step in [`src/ab_stats.py`](src/ab_stats.py); their results match `statsmodels`.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/ab_test_cookie_cats.ipynb
```

The notebook downloads the data (2.7 MB) on first run and saves the figures to `figures/` and the test results to `outputs/`. It also runs in Google Colab after uploading the repository.

## Limitations

- The failed sample ratio check means the result depends on assignment having worked as intended.
- No revenue data: gate_40 might change in-app spending, which this test cannot measure.
- Retention is measured up to 7 days only.

## Data

Cookie Cats A/B test data (90,189 players), published by DataCamp and also shared on Kaggle. The notebook downloads a copy from [this GitHub repository](https://github.com/robguilarr/ab_testing_cookie_cats).
