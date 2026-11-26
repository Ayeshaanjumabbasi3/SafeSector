# SafeSector

SafeSector is the repository for CityMind-Risk, a Streamlit dashboard for weekly H3 risk forecasts and patrol coverage comparisons on the Chicago grid.

## Run locally

Use Python 3.12 from the project root. The included model and compact data exports are enough to open the app.

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Use the virtual environment already in this workspace. For a fresh environment, install the pinned runtime packages before launching.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To rebuild the app exports from the Phase 5 table and the OpenStreetMap extract, install `requirements-dev.txt`, then run `python -m src.make_app_data`. Run `python checks/check_phase9.py` to verify all six pages and the exported inputs.

## Streamlit Community Cloud

Use `app.py` as the entrypoint and select Python 3.12 when creating the app from your GitHub repository. `requirements.txt` pins the Python dependencies and `packages.txt` supplies LightGBM's OpenMP runtime. [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

Include these files in the deployment repository.

| Location | Files |
|---|---|
| Root | `app.py`, `requirements.txt`, `packages.txt`, `.gitignore`, `README.md` |
| Configuration | `.streamlit/config.toml` |
| `src/` | `__init__.py`, `config.py`, `city_graph.py`, `geo.py`, `patrol.py`, `simulate.py`, `explain.py`, `validation.py` |
| `models/` | `lgbm.joblib`, `feature_list.json` |
| `data/processed/` | `app_table.parquet`, `app_roads.parquet`, `app_metadata.json`, `cell_static.parquet`, `clusters.parquet` |
| `reports/` | `hist_rank.csv`, `cluster_profiles.csv`, `val_metrics.json`, `test_metrics.json`, `feature_importance.csv`, `error_by_cluster.csv`, `worst_cells.csv`, `test_year_coverage.csv` |

The table includes validation, test and final forecast inputs. The historical comparison uses the training means in `hist_rank.csv`. The map uses a bundled municipal outline and simplified major roads from the local OpenStreetMap snapshot. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright)

The cell detail shows exact one-, four-, and twelve-week lags relative to the target week, a four-week mean, and road length per square kilometer. The saved feature manifest continues to govern inference. Run `python -m src.simulate --test-year` to regenerate the 52-week coverage comparison.

## Verify the application

Follow the [manual acceptance tests](reports/manual_test_cases.txt) to compare exact H3 patrol locations, coverage, probabilities, and validation messages. For the October example, select the **19 Oct 2026** origin to forecast the week of **26 Oct 2026**. Use 10 patrol units and a one-hop radius, then expand **Patrol locations**.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

See the [test run](test_log.txt), [project report](submission/CityMind-Risk_Report.pdf), [slides](submission/CityMind-Risk_Slides.pptx), and [viva sheet](submission/Viva_Cheat_Sheet.pdf).

See [the phase guide](docs/README_Phases.md) for source data, preprocessing and evaluation.
