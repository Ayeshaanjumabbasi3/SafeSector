# CityMind-Risk
### Spatio-Temporal Violent Crime Risk Forecasting and Patrol Allocation

**Course:** Artificial Intelligence (AI2002), Semester Project, Fall 2026
**Path:** A, Software-Based (Machine Learning + Streamlit)
**Program:** BS Computer Science, group project (2-3 members)
**Final submission:** 6 December 2026 (GCR)
**Live demonstrations:** 7-9 December 2026
National University of Computer and Emerging Sciences, School of Computing, Islamabad Campus

---

## 1. Project Overview

A large city has a fixed number of patrol officers and far more places that might need them. Reported violent crime is not spread evenly: it concentrates in particular neighbourhoods and shifts from week to week. You design and build **CityMind-Risk**, a decision-support system that learns from real incident records and helps a police planner decide where to place patrol units for the coming week.

The city is modelled as a **hexagonal grid graph**. Every cell stores static properties (population density, nearby schools, bars and industrial land) and a dynamic risk level. A machine-learning pipeline forecasts the risk level of every cell for the next week and writes it back into the shared graph, where it acts as an additional travel-cost multiplier. A decision layer then allocates **10 patrol units** to cover as much predicted risk as possible.

You are given the problem and the data source, not the solution. You decide the cell resolution, the features, how risk labels are defined, which models to use and how to justify them.

> **Important note.** This project follows Path A. Its core functionality must depend on a Machine Learning model, and a working Streamlit application is mandatory (deployment on Streamlit Community Cloud earns marks). A dashboard or rule-based program with an AI label is non-compliant. Every member must be able to trace every algorithm from first principles in the viva.

### 1.1 Problem, users and objectives

| Item | Description |
|---|---|
| Real-world problem | Planners must decide each week where to station a limited number of patrol units without knowing where violent crime will occur. Uniform placement wastes officers; placing them only where crime happened last week reacts too late. |
| Users | District-level planners and crime analysts (primary); city administrators who review the weekly plan. |
| Input | A target week; weekly incident history up to that week; static features of every cell; number of patrol units and coverage radius. |
| Output | Predicted risk level (High / Medium / Low) with probabilities for every cell; a risk map; a patrol allocation; an explanation of why a cell is rated High. |

**Measurable objectives**
1. The classifier beats the "same level as last week" baseline on macro-F1 on a held-out test year.
2. The patrol allocation covers a larger share of next week's actual incidents than random and last-week-hotspot placements.
3. Results are reported per class with error analysis.

### Pipeline (Figure 1)

```
Chicago Data Portal (violent crime, 2018-2026)
  -> Cleaning + checks (730,528 incidents)
  -> H3 grid + weekly table (cells x weeks)
  -> Feature engineering (lags, OSM, ACS)
  -> K-Means clusters (unsupervised)
  -> Risk classifier (High / Medium / Low)
  -> Shared city graph (risk = cost multiplier)
  -> Patrol allocation (10 units, greedy)
  -> Streamlit app (risk map | allocation | cell explanation | metrics | event log)
```

---

## 2. The City Model

Chicago is a graph of **H3 hexagonal cells**. You choose the resolution (7 or 8 are the candidates) after measuring how sparse weekly counts are. Each node stores:

- **Location data:** H3 cell id, centroid (lat, lon) and the community area (one of 77) it falls in
- **Population density:** from the ACS table for the cell's community area
- **Points of interest:** counts of schools, hospitals, bars, industrial land use and road density from OpenStreetMap
- **Industrial proximity:** distance in hops to the nearest industrial cell
- **Cluster id:** neighbourhood type from K-Means (Component 3)
- **Incident history:** weekly violent-incident counts and their lags
- **Risk level:** predicted High / Medium / Low with class probabilities, updated every simulation step
- **Patrol flag:** whether a patrol unit is stationed in the cell

Edges connect neighbouring hexagons. Base travel cost is 1.0; the predicted risk of the destination cell multiplies it.

| Predicted risk of destination cell | Cost multiplier (default) | Effective edge cost |
|---|---|---|
| Low | 1.00 | 1.00 |
| Medium | 1.25 | 1.25 |
| High | 1.50 | 1.50 |

> **One shared graph.** The graph is the single source of truth. No module may keep its own copy of the city. When the risk model writes new risk levels, the patrol allocator, the response-cost calculation, the map and the event log must all see the change immediately.

---

## 3. The Data

Path A requires a documented, real dataset. None of it is synthetic.

| Source | What it provides | Use in the project |
|---|---|---|
| Chicago Crimes, 2001 to Present (CPD via City of Chicago Data Portal) `https://data.cityofchicago.org/d/ijzp-q8t2` | One row per incident: date, type, arrest flag, community area, lat/lon | Weekly violent-incident counts per cell: target label and lag features |
| Boundaries - Community Areas `https://data.cityofchicago.org/d/igwz-8jzy` | Polygons of the 77 community areas | Assign each cell to a community area |
| ACS 5-Year Data by Community Area (dataset id `t68z-cikk`) | Population and demographic estimates per community area (estimates, since tracts and community areas do not align) | Population density per cell |
| OpenStreetMap via OSMnx | Schools, hospitals, bars, industrial land use, street network | POI counts, industrial proximity, road density |

### 3.1 What has been extracted and cleaned

The counts in this section describe the original snapshot. The current implementation retains 728,577 incidents after verifying the reported locations against Chicago's official municipal polygon. See the Phase 1 guide and generated cleaning report for the current run.

The file was downloaded through the portal's API with a server-side date filter (2018-01-01 onward): 2,161,394 incidents of all types. The cleaning script reads it in chunks:

- Parse dates, drop unreadable (0 dropped)
- Keep 2018-01-01 onward (0 dropped)
- Drop missing or out-of-Chicago coordinates (34,466)
- Standardise crime-type text, convert flags to True/False
- Keep violent types only: BATTERY, ASSAULT, ROBBERY, WEAPONS VIOLATION, CRIMINAL SEXUAL ASSAULT (including the older spelling CRIM SEXUAL ASSAULT), HOMICIDE (1,393,787 other rows dropped)
- Remove duplicate incident ids (0)
- Drop the last two incomplete weeks (2,613 rows)
- Add week, month, day, hour columns; 13-check verification script (13 passed, 0 failed)

The cleaned file holds **730,528 violent incidents from 1 Jan 2018 to 1 Nov 2026**, with no missing weeks.

| 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to 1 Nov) |
|---|---|---|---|---|---|---|---|---|
| 87,345 | 86,495 | 77,679 | 79,623 | 81,434 | 88,509 | 88,411 | 76,962 | 64,070 |

### 3.2 Time-based train, validation and test split

The model predicts the future from the past, so the split is by time, never random. The first 12 weeks only build lag features, the final incomplete week has no label, and a one-week gap between splits stops labels from overlapping (computed by `splits.py`).

| Split | Weeks | Period (week starting) | Purpose |
|---|---|---|---|
| History | 12 | 2018-01-01 to 2018-03-19 | Lag features only; never used as rows |
| Train | 342 | 2018-03-26 to 2024-10-07 | Fit K-Means and the classifier |
| Validation | 52 | 2024-10-21 to 2025-10-13 | Tune hyper-parameters, choose the model |
| Test | 52 | 2025-10-27 to 2026-10-19 | Final score, used once at the end |

**Leakage rules.** Every statistic used by the model (scalers, K-Means centres, any threshold) is computed from training weeks only. Lag features look backward only. The test period is never used for tuning.

### 3.3 Data limitations (discuss in the report)

- Reported crime is not actual crime: it reflects reporting behaviour and where police already are.
- Locations are approximate block level; ACS figures are estimates aggregated to community areas.
- The implemented static features use fixed ACS and OpenStreetMap snapshots for all modeled weeks. Changes in land use, roads and population over time are outside this retrospective dataset.
- 2020 shows a drop, and 2025-2026 incidents are lower than most earlier years, so the test level differs from training.
- The data is Chicago-specific; conclusions do not automatically transfer.

---

## 4. The Five Components

For each component, justify your choice and compare it briefly with at least one alternative.

### Component 1: Data Engineering and Preprocessing
**Task.** Obtain, clean and verify the incident data. **Technique.** Paged Socrata API download with a server-side filter, chunked pandas cleaning, automated verification. **Output.** Cleaned parquet of 730,528 incidents and a cleaning report with row counts per step. **Why.** Downloading only the needed years and columns keeps the project laptop-sized; the report documents preprocessing as the rubric requires.

### Component 2: Grid Construction and Feature Engineering
**Task.** Turn incident points into a graph-ready weekly table: convert coordinates to an H3 cell, count incidents per cell per week (zeros filled), build lag counts (1, 4, 12 weeks), a rolling mean and the static cell features.
**Label.** The risk level of each cell in the *following* week, defined relative to other cells in the same week (e.g. top third = High). Ties need a documented rule, or a 4-week window can be used.
**Why hexagons.** Every neighbour is the same distance away: clean edges and fair coverage. Alternatives: square grid (diagonals are farther), 77 community areas (too coarse).

### Component 3: Unsupervised Learning, Neighbourhood Clustering
**Task.** Group cells into neighbourhood types without labels. **Technique.** K-Means on standardised static features (population density, POIs, industrial proximity, road density); choose k by silhouette and elbow; describe clusters in words; cluster id becomes a classifier feature. **Why unsupervised.** There is no ground-truth neighbourhood label. The features contain no crime counts, so they cannot leak the target. **Alternatives.** DBSCAN (needs tuned distance, struggles with uneven density); hierarchical clustering (costly).

### Component 4: Supervised Learning, Risk Classification
**Task.** Predict next week's High / Medium / Low per cell. **Technique.** LightGBM or Random Forest, with Logistic Regression as a simple reference. **Why trees.** Tabular data, mixed features, non-linear interactions, feature importances and SHAP. **Alternative.** LSTM/neural net: more engineering, harder to explain.
**Evaluation.** Tune on validation, score test once. Compare with baseline "same level as last week". Report macro-F1, per-class precision/recall, confusion matrix, ordinal error (Low for a High cell is worse than Medium), error analysis by cluster and by cell.
**Fairness.** Do not use demographic composition (e.g. race) as a feature; use density and places only, and explain why.

### Component 5: Decision Layer and Graph Integration, Patrol Allocation
**Task.** Place 10 patrol units so as much predicted risk as possible is covered. A unit covers its own cell and every cell within r hops (r = 1 or 2). Cell risk score: P(Low)x1 + P(Medium)x2 + P(High)x3 (weights are a design choice to justify).
**Technique.** Greedy maximum coverage (classic approximation with a proven guarantee), optionally refined with local-search swaps. **Alternatives.** Exact ILP (heavy, unnecessary at this size); genetic algorithm (the original CityMind brief; slower, harder to justify).
**Graph use.** Risk multipliers change edge costs; Dijkstra gives the effective response cost from patrol cells to every other cell; report the worst case for High-risk cells.
**Evaluation.** On each test week, the share of next week's actual incidents falling in covered cells, versus (a) random placement, (b) last week's ten hottest cells, (c) historical average hottest cells.

---

## 5. System Integration

The five components work together as one system. Evaluation replays the system over the test weeks: one simulation step per week, 12 steps by default (20 allowed). In each step:

1. Load the shared graph with all information up to the current week.
2. The classifier predicts next week's risk for every cell; node risk levels and edge costs are updated.
3. The patrol allocation is recomputed; moves are recorded in the event log.
4. Next week's actual incidents are revealed; coverage is computed and logged.
5. Advance by one week.

The system must show that all components use the same graph, and that changes (new risk level, different number of units, changed multiplier) are immediately visible in the map, allocation, response-cost calculation and log.

---

## 6. The Streamlit Application

It must show the complete flow: input, model execution, understandable result. It must call the real trained model (no hard-coded outputs), and preprocessing at prediction time must match training.

Wireframe elements: week selector, patrol units (1-20), coverage radius (hops), overlay toggles (road network, patrol coverage, risk heatmap), "Run allocation" button, H3 city map (colour = predicted risk, P = patrol unit), selected-cell panel (class, probabilities, top SHAP features), model metrics, live event log.

| Page | Content |
|---|---|
| Overview | Problem, data sources, cleaning summary, time split |
| Risk Map | Choose a week; grid with toggles for road network, patrol coverage, risk heatmap; cluster view |
| Predict a Cell | Choose a cell or community area and week; class, probabilities, SHAP explanation |
| Patrol Allocation | Set units (1-20) and radius; run; coverage and baseline comparison |
| Simulation | Replay test weeks step by step with a live event log |
| Model Evaluation | Macro-F1, per-class recall, confusion matrix, baseline comparison, error analysis |

**Input validation.** Reject out-of-range units, weeks outside the data range, empty selections and non-numeric values with clear messages.
**Deployment.** Push to GitHub, deploy on Streamlit Community Cloud. Commit only the small processed weekly table and saved models, never the raw download; pin package versions in `requirements.txt`.

---

## 7. Deliverables and Timeline

One submission per group, zipped, on GCR only:
- Source code: complete, organised, runnable, commented
- Project report: problem statement, justification, path, objectives, methodology, algorithms, pipeline diagram, dataset, implementation, testing, results, limitations, conclusion
- Live demonstration (every member brings a laptop with the project running)
- Presentation slides
- Evidence of evaluation: metrics, interpreted

### 7.1 Key dates

| Date | Milestone |
|---|---|
| 11 Oct 2026 | Group and path finalised |
| 25 Oct 2026 | Dataset, models and use case finalised |
| 6 Dec 2026 (Sunday) | Final submission on GCR |
| 7-9 Dec 2026 | Final presentations and demonstrations |

### 7.2 Work plan, 25 November to 6 December

| Date | Task |
|---|---|
| 25 Nov | Day 1: download, clean, verify data; define time split (**completed**) |
| 26-27 Nov | H3 grid, weekly table, choose resolution, define labels |
| 28-29 Nov | OpenStreetMap and ACS features; K-Means |
| 30 Nov - 1 Dec | Train and tune classifier, baseline, one test run, SHAP |
| 2 Dec | Patrol allocation, shared graph, simulation and event log |
| 3 Dec | Streamlit app and deployment |
| 4 Dec | Testing with representative, invalid and boundary inputs; collect evidence |
| 5 Dec | Report, slides, pipeline diagram; rehearse viva |
| 6 Dec | Final checks and submission |

### 7.3 Work breakdown

| Member | Main responsibility |
|---|---|
| Member 1 | Data engineering: download, cleaning, verification, H3 grid, weekly table, OSM and ACS features |
| Member 2 | Machine learning: K-Means, classifier, baselines, evaluation, SHAP, error analysis |
| Member 3 | Decision layer and system: allocation, shared graph, simulation, Streamlit, deployment, testing |

Every member must be able to explain the whole pipeline. With two members, combine Member 1 and Member 3 duties.

---

## 8. Evaluation Rubric (Path A, 135 marks)

| # | Criterion | Marks | How this project addresses it |
|---|---|---|---|
| 1 | Problem definition | 6 | Weekly patrol allocation for violent crime; users, input, output, objectives in 1.1 |
| 2 | Dataset and preprocessing | 8 | Documented sources, features, target; cleaning pipeline; time split with leakage rules |
| 3 | Algorithm understanding | 20 | K-Means, tree classifier, greedy coverage, Dijkstra from first principles |
| 4 | Model implementation | 15 | Complete pipeline; consistent preprocessing at inference; real predictions |
| 5 | Model evaluation | 12 | Macro-F1, confusion matrix, per-class recall, ordinal error on unseen test weeks, error analysis |
| 6 | Streamlit application | 20 | Working app with validation and full workflow; deployment (5 marks) |
| 7 | Testing and reliability | 12 | Representative, invalid, boundary inputs with evidence |
| 8 | Individual viva | 10 | Each member traces an input through preprocessing and prediction |
| 9 | Live modification | 10 | Change a setting on the spot and show the system adapts |
| 10 | Report, code, presentation | 12 | Complete report, runnable code, technical slides |
| 11 | Overall technical demonstration | 10 | Working ML solution and key decisions explained |
| | **Total** | **135** | |

**Deductions.** Guidelines not followed: -2. Mandatory deliverable missing: -20%. Application not working live: -20%. Use case not per statement: -30%. Scope unjustified: -30%. Any member without the project running on a laptop at the demo: -20%.

---

## 9. Scope, Ethics and Limitations

**Scope and uniqueness.** CityMind-Risk forecasts violent-crime risk and allocates patrol units. It deliberately excludes ambulance dispatch, emergency routing, traffic-signal control, waste management and other topics other groups may have registered. Keep to the five components and justify any addition.

**Predictive policing is sensitive.** Reported incidents reflect where police are present and what people report. A model trained on them can reinforce existing patterns, and more patrols can increase the incidents recorded. The report must discuss this feedback effect, state that the system supports human decisions and does not replace them, and explain why demographic composition is excluded.

Other limitations: sparse weekly counts at fine resolution; level shift between training and test years; block-level locations; ACS estimates; Chicago only.

---

## 10. Guidance on Using AI Tools

You may use AI tools as a thinking partner, for syntax and debugging, and as a reviewer after writing your own logic. A polished system that nobody can explain in the viva scores poorly. Do not paste the whole statement into a tool and ask for a finished solution.

**Live modification.** A constraint will be changed on the spot. Practise: number of patrol units, coverage radius, risk multipliers, H3 resolution, label definition, split dates, set of crime types; re-run the affected steps and explain the effect.

---

## 11. Quick Reference

| Item | Details |
|---|---|
| Course / path | AI2002, Path A (ML core, Streamlit mandatory) |
| Group size | 2-3 members |
| Language | Python (pandas, scikit-learn, LightGBM, H3, GeoPandas, OSMnx, SHAP, Streamlit) |
| Data | Chicago violent crime, 2018-01-01 to 2026-11-01, 730,528 incidents; plus boundaries, ACS, OSM |
| ML techniques | K-Means; gradient-boosted trees or Random Forest; greedy coverage and Dijkstra |
| Split | Train to 7 Oct 2024; validation 21 Oct 2024 to 13 Oct 2025; test 27 Oct 2025 to 19 Oct 2026 |
| Final submission | 6 December 2026 on GCR (one zip per group) |
| Demonstrations | 7-9 December 2026 |
| Total marks | 135 |

**Dataset citation.** Chicago Police Department, "Crimes - 2001 to Present", City of Chicago Data Portal, https://data.cityofchicago.org/d/ijzp-q8t2 (accessed 25 November 2026).

> **Final reminder.** The best projects are the ones where every member can sit down with the code and explain what happens and why.
