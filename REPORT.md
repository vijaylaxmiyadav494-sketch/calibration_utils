# Calibrated Probability Scoring: Report

## Setup
- **Data:** 30,000 synthetic, noisy, non-linear binary samples (≈21% positives), standing in for a churn or fraud problem.
- **Splits:** 50% train (fit model), 20% calibration (fit calibrator), 30% test (evaluation only). The calibrator never sees training or test data.
- **Models:** Logistic Regression, Random Forest, Gradient Boosting (HistGB), Gaussian Naive Bayes.
- **Calibration:** Platt scaling (sigmoid) and isotonic regression, each applied to the frozen, already-trained model.
- **Metrics:** ECE (10 equal-width bins), Brier score, log loss, AUC. Plots use reliability diagrams.

## Results (test set)

| Model | Method | AUC | Brier | LogLoss | ECE |
|---|---|---|---|---|---|
| Logistic Regression | Uncalibrated | 0.755 | 0.1341 | 0.432 | 0.030 |
| | Platt | 0.755 | 0.1344 | 0.432 | 0.029 |
| | Isotonic | 0.753 | 0.1336 | 0.429 | **0.009** |
| Random Forest | Uncalibrated | 0.932 | 0.0803 | 0.279 | 0.074 |
| | Platt | 0.932 | 0.0718 | 0.247 | 0.015 |
| | Isotonic | 0.931 | 0.0718 | 0.246 | **0.011** |
| Gradient Boosting | Uncalibrated | 0.930 | 0.0707 | 0.247 | 0.025 |
| | Platt | 0.930 | 0.0695 | 0.244 | 0.011 |
| | Isotonic | 0.930 | 0.0693 | 0.242 | **0.010** |
| Naive Bayes | Uncalibrated | 0.764 | 0.1404 | 0.463 | 0.075 |
| | Platt | 0.764 | 0.1317 | 0.425 | 0.022 |
| | Isotonic | 0.762 | 0.1310 | 0.426 | **0.010** |

Figures: `outputs/reliability_diagrams.png`, `outputs/probability_histograms.png`, `outputs/metric_comparison.png`.

## Findings
1. **Ranking and calibration are different properties.** AUC is essentially unchanged by calibration (differences ≤ 0.002), because both methods are monotone mappings. Random Forest and Gradient Boosting have nearly identical AUC (~0.93), yet the uncalibrated forest has three times the ECE.
2. **Each model has its own distortion.**
   - *Random Forest* is under-confident at the extremes: averaging trees pulls probabilities away from 0 and 1. In the reliability diagram its curve crosses the diagonal, predicting about 0.47 where the true rate is about 0.60.
   - *Naive Bayes* is over-confident: its independence assumption double-counts correlated evidence, so the curve sits below the diagonal (predicted about 0.86, observed about 0.69).
   - *Logistic Regression* and *Gradient Boosting* optimise log loss directly and start out reasonably calibrated.
3. **Calibration helps most where the model is worst.** ECE fell from 0.074 to 0.011 for Random Forest (−85%) and from 0.075 to 0.010 for Naive Bayes (−86%), with matching drops in Brier score and log loss.
4. **Platt vs isotonic.** Platt only fits a two-parameter sigmoid, so it corrects the sigmoid-shaped distortion of Random Forest and Naive Bayes well, but it cannot fix other shapes. Logistic Regression is already sigmoid-calibrated, so Platt does nothing. Isotonic is more flexible and gave the lowest ECE everywhere here. With 6,000 calibration samples there was enough data to use it, but with small calibration sets it overfits and Platt is safer.
5. **Cost impact.** With a missed positive costing 5× a false alarm, the cost-optimal threshold is 1/6 ≈ 0.167 *if probabilities are calibrated*. Total cost at that threshold dropped about 10% for Random Forest (2480 → 2234). It was essentially unchanged for Gradient Boosting, which was already close to calibrated, and for Naive Bayes and Logistic Regression (differences of about 1%, which is within noise). Calibration makes a threshold derived from costs trustworthy, but it cannot fix a weak ranking, which is why the two AUC≈0.76 models cost far more than the AUC≈0.93 ones.

## Why calibrated scores matter
Decisions often use the probability itself: a bank prices a loan from expected loss, a hospital escalates care above a risk level, a marketer compares expected revenue against campaign cost. A score of 0.8 that really means 0.6 leads to systematically wrong thresholds, wrong expected-value calculations, and scores that cannot be compared across models or time. A ranking metric like AUC will not reveal this, so calibration should be checked and reported separately.

## Limitations
- Results come from one synthetic dataset and one random split, with no confidence intervals. Differences of about 0.002 in AUC or about 1% in cost should not be read as real effects.
- ECE depends on the binning choice and has some bias with few samples per bin; Brier score and log loss are reported alongside it for that reason.
- Real data would need a calibration set that matches the deployment distribution, and calibration should be re-checked when that distribution drifts.
