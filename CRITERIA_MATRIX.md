# Final acceptance matrix

Basis: repository Project_Documentation.pdf (Parts 1–3, sections 1.2, 1.7, 3.3–3.6), Git blob b050230951c93652a7a2bfb355ea317e01d7aed1; A1–A3 implementation reports; owner-run local verification, notebook and dashboard JSON reports.

Status definitions: PASS = verified in the stated scope; PARTIAL = evidence supports only part; TEAM = official dashboard/team-owned work excluded from this engineering scope; OPTIONAL = not required for core acceptance; OPEN = not established.

| ID | Requirement | Status | Evidence / limitation |
|---|---|---|---|
| FR1 | Load, join and validate source keys | PASS | src/data_understanding.py, src/data_cleaning.py; 1,017,209 rows preserved, 1,115 stores |
| FR2 | Profile, clean, handle missingness/types/duplicates/unusual values | PASS | A1 report, notebooks 01–02, data tests |
| FR3 | Business-aware closures and zero sales | PASS | 172,817 closed rows and 54 open-zero historical rows retained; no absent pairs synthesized |
| FR4 | Prediction-time-safe calendar, store, promo and lag features | PASS | src/feature_engineering.py, 49-day lags and fixed 48-day horizon; leakage tests |
| FR5 | Baseline and regression comparison on same chronological window | PASS | A3 report; seasonal naive, Ridge, RF, HGB; 41,088 validation rows |
| FR6 | MAE, RMSE, RMSPE and limitations | PASS | src/evaluate.py, reports/metrics/model_comparison.csv, independent local metric calculations |
| FR7 | Forecast supported stores/horizon | PASS | 856 official-test stores, 48 days; 41,088 predictions; saved model reload passed |
| FR8 | Official Streamlit overview | TEAM | Local-only Overview page passed automated smoke; official team integration not evaluated |
| FR9 | Official Streamlit forecast and actual/predicted | TEAM | Local-only Forecasting and Model Evaluation pages passed; live open/closed predictions verified |
| FR10 | Official Streamlit store performance | TEAM | Local Store Analytics page passed; backend category summaries and rankings verified |
| FR11 | Official Streamlit promotion/holiday analysis | TEAM | Local Promotions & Holidays page passed; static EDA figures verified |
| FR12 | Dashboard filters | TEAM | Local page smoke passed; manual filter coverage not evidenced; official team UI excluded |
| FR13 | Model metrics and interpretation | PASS (backend) | metrics/model_comparison.csv, feature_importance.csv, ML figures; official display is team-owned |
| FR14 | Export CSV/Excel if time allows | OPTIONAL | Pipeline exports CSV reports and predictions; interactive export not verified |
| FR15 | Automated quality and forecasting tests | PASS | 28/28 clean pytest exit on Windows, including regression after CLI change |

Additional SQL criteria: three relational tables with PK/FK constraints, 18 analytical queries, integrity and SQL/Pandas agreement verified. Product-level and geographic-region fields are absent in Rossmann. StoreType and Assortment are available analytical dimensions, not equivalent product or region fields. Product/region queries and product-level forecasts cannot be demonstrated with these inputs.

| Non-functional category | Status | Evidence / limitation |
|---|---|---|
| Performance | PARTIAL | Core full local verification completed 4m28s, within proposed 30m target on this machine; dashboard 5s page target not timed |
| Accuracy | PASS | 60.7929% relative validation RMSPE improvement vs target 15%; official future labels unavailable |
| Security & data protection | PARTIAL | .gitignore for generated outputs/secrets; dataset license subject to competition rules; no comprehensive secret audit or redistribution permission established |
| Usability | PARTIAL | README and local automated page tests; visual/manual review with 2–3 users not evidenced |
| Reproducibility | PASS for tested workflow | Python 3.11.9 Windows x64, core pins, seed 42, 28 tests, all five notebooks; CLI train/all dispatch not separately tested |
| Maintainability | PASS for core | Modular src, tests, docs, schema, notebooks; no API required |
| Reliability | PASS for tested cases | Duplicate/key/history/horizon checks, DB integrity, zero rule, model reload and tests |
| Documentation | PARTIAL | Planning documentation, A1–A3 reports, README, business report and this matrix; presentation and infographic prepared, binary publication pending |
| Compatibility | PASS for tested environment | Windows x64 Python 3.11.9; no blanket platform claims |

## Delivery gates

- G1 validated raw-to-clean pipeline: PASS.
- G2 model improvement: PASS on development validation, not official test.
- G3 official team interactive dashboard: TEAM; independent local-only test dashboard passed 9/9 pages, not published.
- G4 reproducible GitHub workflow: PASS for tested scope on central/integration; final main publication pending.
- G5 final testing/report/presentation/16:9 infographic: PARTIAL; core tests, final report, presentation and infographic prepared; binary publication and official submission not yet evidenced.
- Documented planned deadline December 4, 2026 has passed. Verification occurred December 10–11, 2026; no claim of on-time official submission.
- Dataset access: verify applicable competition rules and sharing permission before distributing restricted source/derived data. Maintain private access; no history rewrite or public visibility change is authorized.

Overall: core engineering acceptance supported. Complete binary delivery publication, team-owned dashboard integration and submission checks before claiming full capstone acceptance.
