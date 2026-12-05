# Test Error Analysis

This report uses the held-out Q4 test cohort once. The classification threshold was selected on earlier temporal validation cohorts.

- Test customers: 51,088
- Positive rate: 12.58%
- Threshold: 0.57

| Outcome | Count |
|:--|--:|
| True Positive | 2,877 |
| False Positive | 6,202 |
| True Negative | 38,461 |
| False Negative | 3,548 |

## Error profile by recency at cutoff

| Days since last purchase | Customers | Actual repurchase rate | Predicted positive rate |
|:--|--:|--:|--:|
| 0-30 | 6,537 | 19.35% | 33.73% |
| 31-60 | 7,330 | 16.13% | 29.71% |
| 61-90 | 4,454 | 14.98% | 26.29% |
| 91-180 | 17,324 | 11.62% | 16.83% |
| 181-365 | 15,443 | 8.41% | 3.94% |
| 365+ | 0 | nan% | nan% |
