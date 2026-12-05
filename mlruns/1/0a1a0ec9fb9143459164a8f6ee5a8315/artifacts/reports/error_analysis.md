# Test Error Analysis

This report uses the held-out Q4 test cohort once. The classification threshold was selected on earlier temporal validation cohorts.

- Test customers: 51,088
- Positive rate: 12.58%
- Threshold: 0.57

| Outcome | Count |
|:--|--:|
| True Positive | 3,012 |
| False Positive | 6,690 |
| True Negative | 37,973 |
| False Negative | 3,413 |

## Error profile by recency at cutoff

| Days since last purchase | Customers | Actual repurchase rate | Predicted positive rate |
|:--|--:|--:|--:|
| 0-30 | 6,537 | 19.35% | 33.93% |
| 31-60 | 7,330 | 16.13% | 29.39% |
| 61-90 | 4,454 | 14.98% | 26.58% |
| 91-180 | 17,324 | 11.62% | 18.41% |
| 181-365 | 15,443 | 8.41% | 6.19% |
| 365+ | 0 | nan% | nan% |
