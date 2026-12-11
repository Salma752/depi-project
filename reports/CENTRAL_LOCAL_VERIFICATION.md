# Central local verification — P07-CP01

Source revision: `95e4fd9ae106711343c677dd0ef11bc281acff3c`
Tree: `d3d70508596f48ff4313d3769c7f0f4656354d98`

Owner-executed Windows x64 verification (Python 3.11.9), 2026-12-10, 23:42:59–23:47:27 local time. Evidence reviewed: `resume_20261210_234258.log`, `local_verification.json`; published comparison values and locally reported metric values were compared. The source remained unchanged. This is evidence for the integrated revision above, not a claim that later entry-point/notebook/dashboard changes have been executed.

- All 28 tests passed with clean exit using a dedicated pytest temporary directory.
- Full raw-data profile, cleaning, SQLite creation/integrity, 18 queries and 10 EDA figures passed.
- 1,017,209 historical rows; 1,115 stores; total sales 5,873,180,623.
- 798,454 eligible development training rows; 41,088 chronological validation rows.
- Independent metric formulas applied to validation prediction arrays matched recorded model metrics.
- 41,088 forecasts, 5,984 closed-store zero predictions, saved-model reload/inference and raw/source preservation passed.

| Model | MAE | RMSE | RMSPE (%) | R² |
|---|---:|---:|---:|---:|
| Seasonal Naive | 2165.76124 | 3217.41667 | 47.56798 | 0.23869438 |
| Ridge | 1587.01812 | 2144.58125 | 35.83211 | 0.66175652 |
| Random Forest | 777.23820 | 1144.87893 | 18.22845 | 0.90360299 |
| HistGradientBoosting | 770.74279 | 1126.16359 | 18.65001 | 0.90672884 |

Selected model: HistGradientBoosting. Relative RMSPE improvement: 60.7929357%. Baseline, forest and boosting match the published metrics to displayed precision; Ridge has a negligible numerical difference. Official test metrics are unavailable because labels are absent.

The initial interrupted local environment had corrupt installed files; a clean installation repaired it. A later pytest default-temp cleanup permissions error was resolved by isolating the test temporary path; the complete rerun exited successfully. Core dependencies in the updated requirements reflect the successful local runtime. Optional notebook tooling remains to be verified.

Status: integrated core pipeline accepted on this evidence; new CLI, notebook execution, local dashboard and final delivery pending.
