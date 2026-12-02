# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train R2 % | Val R2 % | Gap % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| KNN | 62.7538 | 0.0976 | 28.2485 | 99.82 | 96.14 | 3.68 | Yes | eligible_but_below_r2_tolerance |
| Decision Tree | 0.138 | 0.6411 | 9.2216 | 99.23 | 98.37 | 0.87 | Yes | champion |
| SVR | 29.5755 | 17.1466 | 6.4553 | 99.24 | 96.09 | 3.15 | Yes | eligible_but_below_r2_tolerance |
| Random Forest | 13.3421 | 12.7811 | 25.3396 | 94.35 | 98.79 | -4.43 | Yes | finalist_runner_up |
| Gradient Boosting | 0.6801 | 42.7396 | 4.8669 | 99.55 | 98.98 | 0.58 | Yes | finalist_runner_up |

**Champion:** Decision Tree
