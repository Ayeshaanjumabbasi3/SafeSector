# CityMind-Risk: Phase Guide (start here)

Phases 1–8 are implemented and verified with the real Chicago data. Phase 9 passed local app verification. Phase 10 includes automated tests, browser evidence, manual acceptance cases, and submission materials. The public deployment, team rehearsal, and course submission remain pending. Each phase **needs the files made by the previous phase**, and each ends with a **gate check**.

## Dependency chain

| Phase | File | Needs (from earlier phases) | Produces | Planned day |
|---|---|---|---|---|
| 1 (done) | `PHASE_01_Data_Done.md` | Chicago Data Portal | `crimes_clean.parquet`, `splits.py` | 25 Nov |
| 2 | `PHASE_02_Grid_Weekly_Panel.md` | `crimes_clean.parquet`, `splits.py` | `panel.parquet`, `cells.parquet` | 26 Nov |
| 3 | `PHASE_03_Static_Features_OSM_ACS.md` | `cells.parquet` | `cell_static.parquet` | 27-28 Nov |
| 4 | `PHASE_04_KMeans_Clustering.md` | `cell_static.parquet` | `clusters.parquet`, `models/kmeans.joblib` | 28-29 Nov |
| 5 | `PHASE_05_Feature_Table.md` | `panel`, `cell_static`, `clusters`, `kmeans` | `model_table.parquet`, `models/feature_list.json` | 29-30 Nov |
| 6 | `PHASE_06_Train_Evaluate_Classifier.md` | `model_table`, `feature_list` | `models/lgbm.joblib`, `reports/*` | 30 Nov - 1 Dec |
| 7 | `PHASE_07_Shared_Graph_Patrol_Allocation.md` | `cell_static`, `clusters`, `lgbm.joblib`, `model_table`, `panel` | `src/city_graph.py`, `src/patrol.py` | 2 Dec |
| 8 | `PHASE_08_Simulation_and_Explainability.md` | Phase 7 code + trained model | `src/simulate.py`, `src/explain.py`, event log | 2 Dec |
| 9 | `PHASE_09_Streamlit_App_and_Deployment.md` | everything above | `app.py`, `requirements.txt`, live URL | 3 Dec |
| 10 | `PHASE_10_Testing_Report_Viva.md` | the running app | tests, evidence, report, slides, viva prep | 4-6 Dec |

`00_CityMind-Risk_Project_Statement.md` is the Markdown version of the PDF statement.

## Final folder structure

```
citymind-risk/
  fetch_data.py  clean_data.py  verify_data.py  splits.py        (Phase 1)
  app.py  requirements.txt  requirements-dev.txt  README.md
  src/
    __init__.py  config.py  geo.py                                (Phase 2)
    grid.py                                                       (Phase 2)
    static.py                                                     (Phase 3)
    cluster.py                                                    (Phase 4)
    features.py                                                   (Phase 5)
    train.py                                                      (Phase 6)
    city_graph.py  patrol.py                                      (Phase 7)
    simulate.py  explain.py                                       (Phase 8)
    validation.py  make_app_data.py                               (Phase 9)
  checks/  check_phase2.py ... check_phase8.py
  tests/   test_validation.py  test_graph_patrol.py  test_model.py (Phase 10)
  data/raw/ (gitignored)   data/processed/
  models/  kmeans.joblib  lgbm.joblib  feature_list.json
  reports/ val_metrics.json  test_metrics.json  ...
```

## Rules for working through the phases

1. Open a **new PowerShell window**, activate the venv, and always run from the project root (`citymind-risk`). Use `python -m src.<name>` to run files inside `src`.
2. Run the previous phase's gate check first. If it fails, fix it before moving on.
3. After every phase, `git commit`. Never commit `data/raw/`.
4. Paste the output of each gate check into a notes file. These become your report's evidence.
5. Every phase has a "Be ready to explain" box. That is your viva material (20 marks for algorithm understanding, 10 for the viva).

## Status of the original examples

I ran Phases 2, 4, 5, 6, 7, 8 and 9 (all gate checks, the 32 tests of Phase 10 and every app page, using Streamlit's test runner) end to end on **synthetic stand-in data shaped like yours**, and fixed the bugs that turned up. What I could **not** test, because I have no access to your files or the Chicago/OSM servers:

- **Phase 3** (OSM and ACS download): written against the portal and OSMnx documentation, but never run. The ACS and community-area column names may differ from my guesses; the script stops and prints the real names if so.
- Your real `assign_split()` in `splits.py` (I used a stand-in with the same labels). Phase 1 tells you how to check it.
- Your real numbers: model quality, sparsity of cells and the baseline comparison. They will differ from my synthetic run, and any result is fine as long as you report it honestly.
- The Streamlit Community Cloud deployment itself.

Run every check from the project root, for example `python checks\check_phase2.py`. If something breaks, paste the full error and the phase number.
