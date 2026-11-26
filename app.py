"""CityMind-Risk Streamlit dashboard."""

import json
from dataclasses import dataclass
from functools import lru_cache

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from shapely import orient_polygons
from shapely.geometry import mapping, shape

from src.city_graph import CityGraph
from src.config import LEVEL_NAMES, MODELS, MULTIPLIERS, PROC, REPORTS
from src.explain import explain_row
from src.geo import cell_polygon
from src.patrol import (coverage_share, covered_cells, greedy_allocate, local_search, objective,
                        random_baseline, top_k_cells)
from src.simulate import COVERAGE_COLUMNS, STRATEGIES, WEEK, default_weeks, predict_week, run_simulation
from src.validation import validate_cell, validate_radius, validate_steps, validate_units, validate_week


PAGES = ("Overview", "Risk Map", "Predict a Cell", "Patrol Allocation", "Simulation", "Model Evaluation")
RISK_COLORS = ["#3D9C83", "#E3A845", "#CB5861"]
CLUSTER_COLORS = ["#417DA5", "#288D76", "#CD7555", "#8969A6", "#D6A33A", "#638D66", "#AF5F8D", "#498BA1"]
SPLIT_NAMES = {"train": "Training", "val": "Validation", "test": "Test", "unlabeled": "Final forecast"}
MODEL_NAMES = {"baseline_last_week_level": "Last-week baseline", "logistic_regression": "Logistic regression",
               "lightgbm": "LightGBM"}


@dataclass(frozen=True)
class Assets:
    model: object
    features: list
    table: pd.DataFrame
    static: pd.DataFrame
    history: dict
    metadata: dict
    roads: list
    cluster_names: dict
    validation: dict
    test: dict


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def load_assets(revision):
    """Cache the current local data export and model revision."""
    model = joblib.load(MODELS / "lgbm.joblib")
    features = read_json(MODELS / "feature_list.json")
    table = pd.read_parquet(PROC / "app_table.parquet")
    static = pd.read_parquet(PROC / "cell_static.parquet").merge(
        pd.read_parquet(PROC / "clusters.parquet"), on="cell", validate="one_to_one")
    history = pd.read_csv(REPORTS / "hist_rank.csv").set_index("cell")["mean_count"].to_dict()
    metadata = read_json(PROC / "app_metadata.json")
    paths = pd.read_parquet(PROC / "app_roads.parquet")["path"]
    roads = [np.asarray(list(path), dtype=float).tolist() for path in paths]
    cluster_names = pd.read_csv(REPORTS / "cluster_profiles.csv").set_index("cluster")["name"].to_dict()
    if (features != list(model.feature_name_) or set(static["cell"]) != set(history) or
            set(static["cluster"]) != set(cluster_names)):
        raise ValueError("The deployment data and trained model use different inputs.")
    return Assets(model, features, table, static, history, metadata, roads, cluster_names,
                  read_json(REPORTS / "val_metrics.json"), read_json(REPORTS / "test_metrics.json"))


def target_caption(origin):
    st.caption(f"Origin week {origin:%d %b %Y} · Forecast for the week of {origin + WEEK:%d %b %Y}")


def forecast(cg, assets, origin):
    rows = assets.table.loc[assets.table["week_start"].eq(origin)]
    if cg.G.graph.get("week_start") != origin:
        probabilities = predict_week(assets.model, assets.features, rows)
        cg.set_week(rows)
        cg.set_risk(probabilities)
        cg.set_patrols([])
        cg.log(0, f"Forecast updated for origin {origin.date()} and edge costs recomputed")
    return rows


def area_name(assets, area):
    return assets.metadata["areas"].get(str(int(area)), str(area))


def geo_feature(geometry, **properties):
    return {"type": "Feature", "geometry": geometry, "properties": properties}


@lru_cache(maxsize=2_000)
def hex_geometry(cell):
    return mapping(orient_polygons(cell_polygon(cell), exterior_cw=True))


def map_layers(cg, assets, shading="Risk", roads=False, coverage=False):
    outline = geo_feature(mapping(orient_polygons(shape(assets.metadata["city_geometry"]), exterior_cw=True)))
    layers = [alt.Chart(alt.Data(values=[outline]), name="city-outline")
              .mark_geoshape(fill="#E6EEF2", stroke="#7C98A9", strokeWidth=1)]
    nodes = {
        cell: geo_feature(hex_geometry(cell), cell=cell, area=area_name(assets, node["community_area"]),
                          risk=LEVEL_NAMES[node["risk_level"]], high_probability=node["p"][2],
                          cluster=assets.cluster_names[node["cluster"]],
                          fill=RISK_COLORS[node["risk_level"]] if shading == "Risk"
                          else CLUSTER_COLORS[node["cluster"] % len(CLUSTER_COLORS)])
        for cell, node in cg.G.nodes(data=True)
    }
    tooltip = [alt.Tooltip("properties.area:N", title="Community"), alt.Tooltip("properties.cell:N", title="Cell"),
               alt.Tooltip("properties.risk:N", title="Forecast"),
               alt.Tooltip("properties.high_probability:Q", title="High probability", format=".1%"),
               alt.Tooltip("properties.cluster:N", title="Cluster")]
    if shading != "None":
        layers.append(alt.Chart(alt.Data(values=list(nodes.values())), name="cell-shading")
                      .mark_geoshape(stroke="#315062", strokeWidth=0.3, opacity=0.92)
                      .encode(color=alt.Color("properties.fill:N", scale=None, legend=None), tooltip=tooltip))
    if roads:
        routes = geo_feature({"type": "MultiLineString", "coordinates": assets.roads})
        layers.append(alt.Chart(alt.Data(values=[routes]), name="major-roads")
                      .mark_geoshape(filled=False, stroke="#223A55", strokeWidth=0.55, opacity=0.65))
    patrols = cg.patrol_cells()
    if coverage and patrols:
        radius = cg.G.graph["patrol_radius"]
        cells = covered_cells(cg, patrols, radius)
        layers.append(alt.Chart(alt.Data(values=[nodes[cell] for cell in sorted(cells)]), name="patrol-covered")
                      .mark_geoshape(fillOpacity=0.13, fill="#1F62D5", stroke="#1653A7", strokeWidth=1.3)
                      .encode(tooltip=tooltip))
        points = [{"lng": cg.G.nodes[cell]["lng"], "lat": cg.G.nodes[cell]["lat"], "marker": "P"}
                  for cell in patrols]
        patrol_layer = alt.Chart(alt.Data(values=points)).encode(longitude="lng:Q", latitude="lat:Q")
        layers.append(patrol_layer.mark_circle(size=210, opacity=1, color="#14283C", stroke="#fff", strokeWidth=1)
                      .properties(name="patrol-points"))
        layers.append(patrol_layer.mark_text(color="#fff", fontWeight="bold", fontSize=11)
                      .encode(text="marker:N").properties(name="patrol-markers"))
    return alt.layer(*layers).project(type="mercator", fit=outline).properties(height=520).configure_view(stroke=None)


def show_map(cg, assets, shading="Risk", roads=False, coverage=False, key="city-map"):
    st.altair_chart(map_layers(cg, assets, shading, roads, coverage), key=key,
                    alt="Chicago H3 forecast map with selectable road, cluster and patrol layers")
    if shading == "Risk":
        st.caption("Risk shading · Green Low · Amber Medium · Red High")
    if shading == "Neighborhood clusters":
        st.caption("Cell colors show K-Means neighborhood groups. Hover over a cell for its community and risk.")
        with st.expander("Neighborhood group profiles"):
            st.dataframe(pd.DataFrame([{"Cluster": n, "Profile": name}
                                       for n, name in sorted(assets.cluster_names.items())]), hide_index=True)
    if roads:
        st.caption("Major driving roads © OpenStreetMap contributors")
    if coverage and cg.patrol_cells():
        st.caption(f"Blue outline · {cg.G.graph['patrol_radius']}-hop coverage · P marks a patrol location")


def overview(assets):
    st.title("Chicago weekly patrol planning")
    st.write("Forecast next-week violent-crime risk by H3 cell and compare patrol coverage against three baselines. "
             "CityMind-Risk supports human planning decisions.")
    cleaned = assets.metadata["clean_incidents"]
    raw = assets.metadata["raw_incidents"]
    model_f1 = assets.test["lightgbm"]["macro_f1"]
    baseline_f1 = assets.test["baseline_last_week_level"]["macro_f1"]
    cards = st.columns(3)
    cards[0].metric("Cleaned incidents", f"{cleaned:,}")
    cards[1].metric("Modeled H3 cells", f"{assets.metadata['grid_cells']:,}")
    cards[2].metric("Held-out macro-F1", f"{model_f1:.4f}", f"{(model_f1 - baseline_f1) * 100:+.2f} pts")
    left, right = st.columns([1, 1.15])
    with left:
        st.subheader("Data and cleaning")
        st.write(
            f"The pipeline screened {raw:,} Chicago incident records for date, coordinates, duplicate IDs and "
            "violent-crime categories. It excludes the final two weeks from the cleaned observation window."
        )
        st.markdown(
            "[Chicago incident records](https://data.cityofchicago.org/d/ijzp-q8t2) · "
            "[Official community areas](https://data.cityofchicago.org/d/igwz-8jzy) · "
            "[ACS population estimates](https://data.cityofchicago.org/d/t68z-cikk) · "
            "[OpenStreetMap](https://www.openstreetmap.org/copyright)"
        )
        with st.expander("Cleaning counts"):
            counts = pd.Series(assets.metadata["cleaning_steps"], name="Rows excluded")
            st.dataframe(counts, column_config={"_index": "Cleaning step"})
    with right:
        st.subheader("Chronological split")
        split = pd.DataFrame(assets.metadata["splits"])
        split["split"] = split["split"].map(SPLIT_NAMES)
        st.dataframe(split.rename(columns={"split": "Period", "first": "First origin", "last": "Last origin",
                                           "weeks": "Weeks"}), hide_index=True)
        st.caption("History and gap weeks provide past observations for rolling features.")
    st.info("Recorded incidents reflect reporting behavior and prior police activity. "
            "Patrol changes can also affect what gets recorded. The model excludes demographic composition.")


def risk_map(cg, assets, origin):
    st.title("Risk Map")
    target_caption(origin)
    forecast(cg, assets, origin)
    shade, roads, patrol = st.columns([2.2, 1, 1])
    shading = shade.radio("Cell shading", ["Risk", "Neighborhood clusters", "None"], horizontal=True)
    show_roads = roads.checkbox("Road network")
    show_coverage = patrol.checkbox("Patrol coverage")
    show_map(cg, assets, shading, show_roads, show_coverage)
    if show_coverage and not cg.patrol_cells():
        st.info("Run an allocation for this forecast week to show patrol coverage.")


def cell_prediction(cg, assets, origin):
    st.title("Predict a Cell")
    target_caption(origin)
    rows = forecast(cg, assets, origin)
    areas = sorted({node["community_area"] for _, node in cg.G.nodes(data=True)}, key=lambda n: area_name(assets, n))
    area_col, cell_col = st.columns([1, 1])
    area = area_col.selectbox("Community area", [0, *areas],
                              format_func=lambda n: "All community areas" if n == 0 else area_name(assets, n))
    cells = sorted(cell for cell, node in cg.G.nodes(data=True) if area == 0 or node["community_area"] == area)
    cell = validate_cell(cell_col.selectbox("Cell", cells, key=f"predict_cell_{area}"), cells)
    node = cg.G.nodes[cell]
    predicted = node["risk_level"]
    st.subheader(f"{LEVEL_NAMES[predicted]} risk · {area_name(assets, node['community_area'])}")
    cards = st.columns(3)
    for card, label, probability in zip(cards, LEVEL_NAMES, node["p"]):
        card.metric(f"{label} probability", f"{probability:.1%}")
    class_idx = st.selectbox("Explain class", list(range(len(LEVEL_NAMES))), index=predicted,
                             format_func=LEVEL_NAMES.__getitem__)
    row = rows.loc[rows["cell"].eq(cell)]
    contributions, bias = explain_row(assets.model, row, assets.features, class_idx=class_idx)
    st.subheader("What influenced this prediction")
    st.caption(f"TreeSHAP contributions to the {LEVEL_NAMES[class_idx]} score before softmax. "
               f"Model bias {bias:+.3f}.")
    st.bar_chart(contributions, horizontal=True, color="#137C80")
    with st.expander("Feature values and contributions"):
        detail = contributions.rename_axis("Feature").reset_index()
        detail["Observed value"] = row[detail["Feature"].to_list()].iloc[0].to_numpy()
        st.dataframe(detail, hide_index=True)
    with st.expander("Observed incident history"):
        observed = pd.DataFrame({
            "Measure": ["1 week before target", "4 weeks before target", "12 weeks before target",
                        "Average weekly count over the last 4 weeks", "Road length per square kilometer"],
            "Value": [node["lag_1w"], node["lag_4w"], node["lag_12w"], node["mean_4w"],
                      node["road_km_per_km2"]],
        })
        st.dataframe(observed, hide_index=True)


def response_metrics(cg):
    costs = cg.response_costs()
    high = {cell for cell, node in cg.G.nodes(data=True) if node["risk_level"] == 2}
    reachable = high & costs.keys()
    maximum = max((costs[cell] for cell in reachable), default=None)
    unreachable = len(high) - len(reachable)
    cards = st.columns(3)
    cards[0].metric("Patrol units", len(cg.patrol_cells()))
    cards[1].metric("Worst reachable High cost", f"{maximum:.2f}" if maximum is not None else "N/A")
    cards[2].metric("Unreachable High cells", unreachable)
    st.caption("Response costs use graph cost units.")


def coverage_frame(cg, assets, rows, radius):
    actual = rows.set_index("cell")["next_count"].dropna().to_dict()
    if not actual:
        return None
    patrols = cg.patrol_cells()
    k = len(patrols)
    last = {cell: node["count"] for cell, node in cg.G.nodes(data=True)}
    shares = [
        coverage_share(cg, patrols, radius, actual),
        random_baseline(cg, k, radius, actual),
        coverage_share(cg, top_k_cells(last, k), radius, actual),
        coverage_share(cg, top_k_cells(assets.history, k), radius, actual),
    ]
    return pd.DataFrame({"Strategy": STRATEGIES, "Observed incidents covered": shares})


def allocation(cg, assets, origin):
    st.title("Patrol Allocation")
    target_caption(origin)
    units, distance, action = st.columns([1, 1, 1], vertical_alignment="bottom")
    units_text = units.text_input("Patrol units", "10", key="allocation_units")
    radius_text = distance.text_input("Coverage radius in hops", "1", key="allocation_radius")
    if action.button("Run allocation", type="primary"):
        k, radius = validate_units(units_text), validate_radius(radius_text)
        forecast(cg, assets, origin)
        selected = local_search(cg, greedy_allocate(cg, k, radius), radius)
        cg.set_patrols(selected, radius=radius)
        cg.log(0, f"Placed {len(selected)} patrol units at radius {radius} for origin {origin.date()}")

    rows = forecast(cg, assets, origin)
    if not cg.patrol_cells():
        st.info("Choose 1 to 20 units and a radius of 1 to 3 hops, then run allocation.")
        return
    radius = cg.G.graph["patrol_radius"]
    response_metrics(cg)
    st.caption(f"Radius {radius} hops · Expected risk covered {objective(cg, cg.patrol_cells(), radius):.1f}")
    with st.expander("Patrol locations"):
        locations = []
        for cell in cg.patrol_cells():
            node = cg.G.nodes[cell]
            locations.append({"H3 cell": cell, "Community area": area_name(assets, node["community_area"]),
                              "Latitude": node["lat"], "Longitude": node["lng"]})
        st.dataframe(pd.DataFrame(locations), hide_index=True, column_config={
            "Latitude": st.column_config.NumberColumn(format="%.6f"),
            "Longitude": st.column_config.NumberColumn(format="%.6f"),
        })
    show_map(cg, assets, coverage=True, key="allocation-map")
    comparison = coverage_frame(cg, assets, rows, radius)
    if comparison is None:
        st.info("Coverage is unavailable for this forecast because the target week's counts are missing.")
    else:
        st.subheader("Observed coverage comparison")
        st.dataframe(comparison, hide_index=True, column_config={
            "Observed incidents covered": st.column_config.NumberColumn(format="percent")
        })


def simulation(cg, assets):
    st.title("Simulation")
    fields = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
    steps_text = fields[0].text_input("Replay weeks", "12", key="simulation_steps")
    units_text = fields[1].text_input("Patrol units", "10", key="simulation_units")
    radius_text = fields[2].text_input("Coverage radius in hops", "1", key="simulation_radius")
    if fields[3].button("Run simulation", type="primary"):
        steps = validate_steps(steps_text)
        k, radius = validate_units(units_text), validate_radius(radius_text)
        weeks = default_weeks(assets.table, steps)
        progress = st.progress(0, text="Starting the held-out replay")
        live = st.empty()

        def show_step(step):
            progress.progress(step / steps, text=f"Completed week {step} of {steps}")
            live.code("\n".join(cg.events[-6:]), language=None)

        result = run_simulation(cg, assets.model, assets.features, assets.table, weeks, k, radius, assets.history,
                                on_step=show_step)
        st.session_state["simulation_result"] = result
        st.session_state["origin_after_replay"] = pd.Timestamp(result["origin_week"].iloc[-1])
        st.rerun()
    result = st.session_state.get("simulation_result")
    if result is None:
        st.info("Replay up to 20 test weeks to see coverage and patrol movements.")
        return
    st.subheader("Coverage by forecast origin")
    chart = result.set_index("origin_week")[COVERAGE_COLUMNS].copy()
    chart.columns = STRATEGIES
    st.line_chart(chart.mul(100), y_label="Observed incidents covered (%)",
                  color=["#137C80", "#9DAEBB", "#BE641D", "#655099"])
    if cg.patrol_cells():
        st.subheader("Current graph response costs")
        response_metrics(cg)
    st.subheader("Live event log")
    st.code("\n".join(cg.events), language=None, height=320)
    with st.expander("Weekly coverage and response-cost table"):
        st.dataframe(result, hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="percent") for c in COVERAGE_COLUMNS})


def model_evaluation(assets):
    st.title("Model Evaluation")
    results = []
    for split, values in (("Validation", assets.validation), ("Test", assets.test)):
        for name, label in MODEL_NAMES.items():
            if name in values:
                metric = values[name]
                results.append({"Split": split, "Model": label, "Macro-F1": metric["macro_f1"],
                                "Accuracy": metric["accuracy"], "Ordinal MAE": metric["ordinal_mae"],
                                "Severe error rate": metric["severe_error_rate"]})
    st.dataframe(pd.DataFrame(results), hide_index=True, column_config={
        "Accuracy": st.column_config.NumberColumn(format="percent"),
        "Severe error rate": st.column_config.NumberColumn(format="percent"),
    })
    test = assets.test["lightgbm"]
    metrics_col, matrix_col = st.columns(2)
    metrics_col.subheader("Held-out class performance")
    metrics_col.dataframe(pd.DataFrame({"Precision": test["precision"], "Recall": test["recall"]}),
                          column_config={"Precision": st.column_config.NumberColumn(format="percent"),
                                         "Recall": st.column_config.NumberColumn(format="percent")})
    matrix_col.subheader("Test confusion matrix")
    matrix_col.dataframe(pd.DataFrame(test["confusion_matrix_rows_true_cols_pred"],
                                      index=[f"True {label}" for label in LEVEL_NAMES],
                                      columns=[f"Predicted {label}" for label in LEVEL_NAMES]))
    for title, filename in (("Feature importance", "feature_importance.csv"),
                            ("Errors by cluster", "error_by_cluster.csv"),
                            ("Highest-error cells", "worst_cells.csv")):
        with st.expander(title):
            st.dataframe(pd.read_csv(REPORTS / filename), hide_index=True)
    with st.expander("Patrol coverage across the test year"):
        replay = pd.read_csv(REPORTS / "test_year_coverage.csv")
        st.caption(f"{len(replay)} held-out weeks · {replay['patrol_units'].iloc[0]} units · "
                   f"{replay['radius'].iloc[0]}-hop coverage")
        comparison = pd.DataFrame({"Strategy": STRATEGIES, "Mean observed coverage": replay[COVERAGE_COLUMNS].mean()})
        st.dataframe(comparison, hide_index=True, column_config={
            "Mean observed coverage": st.column_config.NumberColumn(format="percent")
        })


def main():
    st.set_page_config(page_title="CityMind-Risk", layout="wide")
    try:
        revision = ((PROC / "app_metadata.json").stat().st_mtime_ns,
                    (MODELS / "lgbm.joblib").stat().st_mtime_ns)
        assets = load_assets(revision)
    except (OSError, ValueError) as exc:
        st.error(f"Could not load the deployment data. {exc}")
        return
    if st.session_state.get("city_revision") != revision:
        st.session_state["cg"] = CityGraph(assets.static)
        st.session_state["city_revision"] = revision
    cg = st.session_state["cg"]

    st.sidebar.title("CityMind-Risk")
    st.sidebar.caption("Chicago weekly planning")
    page = st.sidebar.radio("Workspace", PAGES, label_visibility="collapsed", key="page")
    weeks = sorted(pd.Timestamp(week) for week in assets.table["week_start"].unique())
    pending = st.session_state.pop("origin_after_replay", None)
    if pending is not None:
        st.session_state["origin_week"] = pending
    elif "origin_week" not in st.session_state:
        st.session_state["origin_week"] = weeks[-1]

    def format_week(week):
        return f"{week:%d %b %Y}" + (" · Final forecast" if week == weeks[-1] else "")

    origin = st.sidebar.selectbox("Origin week", weeks, format_func=format_week, key="origin_week")
    with st.sidebar.expander("Response cost multipliers", expanded=True):
        med = st.slider("Medium multiplier", 1.0, 3.0, float(MULTIPLIERS[1]), 0.05)
        high = st.slider("High multiplier", 1.0, 3.0, float(MULTIPLIERS[2]), 0.05)
        if high < med:
            st.caption(f"Effective High multiplier is {med:.2f}.")
        proposed = {0: 1.0, 1: med, 2: max(high, med)}
        if cg.mult != proposed:
            cg.set_multipliers(proposed)
            cg.log(0, f"Response cost multipliers updated to Medium ×{med:.2f}, High ×{proposed[2]:.2f}")

    try:
        origin = validate_week(origin, weeks)
        if page == "Overview":
            overview(assets)
        elif page == "Risk Map":
            risk_map(cg, assets, origin)
        elif page == "Predict a Cell":
            cell_prediction(cg, assets, origin)
        elif page == "Patrol Allocation":
            allocation(cg, assets, origin)
        elif page == "Simulation":
            simulation(cg, assets)
        else:
            model_evaluation(assets)
    except ValueError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
