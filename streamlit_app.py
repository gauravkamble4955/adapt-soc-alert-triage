"""Compact Streamlit demo for comparing every trained SALAD triage model."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = APP_DIR / "saved_pipeline"
DEFAULT_TRACE_FILE = ARTIFACT_DIR / "held_out_test_dataset.csv"

MODEL_FILES = {
    "XGBoost": "xgb_model.joblib",
    "Random Forest": "rf_model.joblib",
    "Deep Neural Network": "dnn_model.keras",
    "Logistic Regression": "lr_model.joblib",
}
MODEL_ORDER = list(MODEL_FILES)
INPUT_COLUMNS = [
    "src_port",
    "dst_port",
    "protocol",
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "flow_bytes_per_sec",
    "alert_count_1h",
    "alert_count_24h",
    "is_repeated_target",
    "hour_of_day",
    "day_of_week",
]
NUMERIC_COLUMNS = [
    "src_port",
    "dst_port",
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "flow_bytes_per_sec",
    "alert_count_1h",
    "alert_count_24h",
    "hour_of_day",
]
WIDGET_KEYS = {column: f"input_{column}" for column in INPUT_COLUMNS}
DAY_OPTIONS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
DEFAULT_ALERT = {
    "src_port": 33221,
    "dst_port": 443,
    "protocol": "tcp",
    "flow_duration": 1.0,
    "total_fwd_packets": 10,
    "total_bwd_packets": 8,
    "flow_bytes_per_sec": 1000.0,
    "alert_count_1h": 0,
    "alert_count_24h": 0,
    "is_repeated_target": False,
    "hour_of_day": 12,
    "day_of_week": "Monday",
}
BENCHMARK_RESULTS = pd.DataFrame(
    [
        ["XGBoost", 0.8937, 0.8828, 0.8956, 0.8863, 0.9772, 0.0513],
        ["Random Forest", 0.8908, 0.8780, 0.8885, 0.8816, 0.9743, 0.0528],
        ["Deep Neural Network", 0.8316, 0.8208, 0.8303, 0.8225, 0.9536, 0.0832],
        ["Logistic Regression", 0.6843, 0.6840, 0.6957, 0.6790, 0.8814, 0.1531],
    ],
    columns=["Model", "Accuracy", "Precision", "Recall", "Macro F1", "ROC-AUC", "FPR"],
)


st.set_page_config(
    page_title="SALAD model comparison",
    page_icon=":material/security:",
    layout="wide",
)


@st.cache_data
def load_metadata(artifact_dir: Path) -> dict[str, Any]:
    """Load the frozen preprocessing metadata."""
    with (artifact_dir / "preprocessing_meta.json").open(encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_default_trace(trace_path: Path) -> pd.DataFrame:
    """Load the built-in held-out trace once."""
    return pd.read_csv(trace_path)


@st.cache_data(max_entries=5)
def load_uploaded_trace(file_bytes: bytes) -> pd.DataFrame:
    """Parse an uploaded CSV trace and cache it by file content."""
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_resource
def load_pipeline(artifact_dir: Path):
    """Load all models and frozen preprocessing artifacts once per server."""
    required = [
        *MODEL_FILES.values(),
        "scaler.joblib",
        "label_encoder.joblib",
        "preprocessing_meta.json",
    ]
    missing = [name for name in required if not (artifact_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing saved pipeline artifacts: " + ", ".join(missing)
        )

    models = {
        name: joblib.load(artifact_dir / filename)
        for name, filename in MODEL_FILES.items()
        if name != "Deep Neural Network"
    }

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    models["Deep Neural Network"] = tf.keras.models.load_model(
        artifact_dir / MODEL_FILES["Deep Neural Network"], compile=False
    )
    models = {name: models[name] for name in MODEL_ORDER}

    scaler = joblib.load(artifact_dir / "scaler.joblib")
    label_encoder = joblib.load(artifact_dir / "label_encoder.joblib")
    metadata = load_metadata(artifact_dir)
    return models, scaler, label_encoder, metadata


def validate_trace(trace: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the columns needed by the prediction interface."""
    if trace.empty:
        raise ValueError("The trace file contains no events.")

    normalized = trace.copy()
    normalized.columns = [str(column).strip() for column in normalized.columns]
    missing = [column for column in INPUT_COLUMNS if column not in normalized.columns]
    if missing:
        raise ValueError(
            "The trace is missing required columns: " + ", ".join(missing)
        )

    for column in NUMERIC_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    return normalized.reset_index(drop=True)


def preprocess_alert(raw_alert: pd.DataFrame, scaler, metadata: dict) -> pd.DataFrame:
    """Reproduce the frozen training transformations without fitting input data."""
    feature_columns = metadata["feature_columns"]
    top_protocols = metadata["top_protocols"]
    skewed_features = metadata["skewed_features"]
    categorical_features = metadata["categorical_features"]
    training_medians = (
        pd.Series(metadata["training_medians"], dtype=float)
        .reindex(feature_columns)
        .fillna(0.0)
    )

    prepared = raw_alert.copy()
    for column in NUMERIC_COLUMNS:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared["protocol"] = prepared["protocol"].where(
        prepared["protocol"].isin(top_protocols), other="other"
    )
    prepared["is_repeated_target"] = prepared["is_repeated_target"].astype(int)
    prepared[skewed_features] = np.log1p(prepared[skewed_features].clip(lower=0))

    encoded = pd.get_dummies(
        prepared, columns=categorical_features, drop_first=False
    )
    encoded = encoded.reindex(columns=feature_columns, fill_value=0).astype(float)
    encoded = encoded.replace([np.inf, -np.inf], np.nan).fillna(training_medians)

    return pd.DataFrame(
        scaler.transform(encoded),
        columns=feature_columns,
        index=encoded.index,
    )


def predict_with_all_models(
    raw_alert: pd.DataFrame, models: dict, scaler, encoder, metadata: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one prediction and a full class distribution for every model."""
    features = preprocess_alert(raw_alert, scaler, metadata)
    rows = []
    probability_rows = []

    for model_name, model in models.items():
        if model_name == "Deep Neural Network":
            probabilities = np.asarray(
                model.predict(features.to_numpy(dtype="float32"), verbose=0)
            )[0]
        else:
            probabilities = np.asarray(model.predict_proba(features))[0]

        encoded_prediction = int(np.argmax(probabilities))
        prediction = str(encoder.inverse_transform([encoded_prediction])[0])
        confidence = float(probabilities[encoded_prediction])
        rows.append(
            {
                "Model": model_name,
                "Prediction": prediction,
                "Confidence": confidence,
            }
        )
        for class_name, probability in zip(encoder.classes_, probabilities):
            probability_rows.append(
                {
                    "Triage decision": str(class_name).capitalize(),
                    "Model": model_name,
                    "Probability": float(probability),
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(probability_rows)


def parse_bool(value: Any) -> bool:
    """Interpret common CSV boolean representations."""
    if pd.isna(value):
        return bool(DEFAULT_ALERT["is_repeated_target"])
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "t"}
    return bool(value)


def finite_or_default(value: Any, default: float) -> float:
    """Return a finite numeric value suitable for a Streamlit widget."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float(default)
    return numeric if np.isfinite(numeric) else float(default)


def widget_values_from_row(row: pd.Series, protocol_options: list[str]) -> dict:
    """Convert one trace row into bounded, widget-safe values."""
    values = {
        column: row.get(column, default) for column, default in DEFAULT_ALERT.items()
    }
    protocol = str(values["protocol"]).strip().lower()
    values["protocol"] = protocol if protocol in protocol_options else "other"
    day = str(values["day_of_week"]).strip().capitalize()
    values["day_of_week"] = day if day in DAY_OPTIONS else DEFAULT_ALERT["day_of_week"]
    values["is_repeated_target"] = parse_bool(values["is_repeated_target"])

    for column in NUMERIC_COLUMNS:
        values[column] = finite_or_default(values[column], DEFAULT_ALERT[column])

    values["src_port"] = int(np.clip(values["src_port"], 0, 65535))
    values["dst_port"] = int(np.clip(values["dst_port"], 0, 65535))
    values["total_fwd_packets"] = max(0, int(values["total_fwd_packets"]))
    values["total_bwd_packets"] = max(0, int(values["total_bwd_packets"]))
    values["alert_count_1h"] = max(0, int(values["alert_count_1h"]))
    values["alert_count_24h"] = max(0, int(values["alert_count_24h"]))
    values["hour_of_day"] = int(np.clip(values["hour_of_day"], 0, 23))
    values["flow_duration"] = max(0.0, values["flow_duration"])
    values["flow_bytes_per_sec"] = max(0.0, values["flow_bytes_per_sec"])
    return values


def load_row_into_widgets(row: pd.Series, protocol_options: list[str]) -> None:
    """Replace all editable fields with values from the selected trace row."""
    for column, value in widget_values_from_row(row, protocol_options).items():
        st.session_state[WIDGET_KEYS[column]] = value


def move_event(offset: int, total_events: int) -> None:
    """Move the trace cursor while staying inside the available rows."""
    current = int(st.session_state.get("event_number", 1))
    st.session_state.event_number = min(max(current + offset, 1), total_events)


def restore_trace_row() -> None:
    """Mark the selected row for reloading on the next script run."""
    st.session_state.loaded_row_marker = None


st.title("Network alert triage — all-model demo")
st.caption(
    "Step through a real held-out trace, edit any feature, and compare every trained model instantly."
)

try:
    metadata = load_metadata(ARTIFACT_DIR)
    default_trace = validate_trace(load_default_trace(DEFAULT_TRACE_FILE))
except Exception as exc:
    st.error(
        "The saved pipeline metadata or held-out trace could not be loaded.",
        icon=":material/error:",
    )
    st.exception(exc)
    st.stop()

protocol_options = metadata["top_protocols"] + ["other"]
st.session_state.setdefault("event_number", 1)
st.session_state.setdefault("trace_signature", None)
st.session_state.setdefault("loaded_row_marker", None)

input_column, output_column = st.columns([1, 2.15], vertical_alignment="top")

with input_column:
    with st.container(border=True, gap="small"):
        st.subheader("Trace event and inputs")
        uploaded_file = st.file_uploader(
            "Upload a CSV trace",
            type=["csv"],
            help="The built-in 30,000-event held-out trace is used when no file is uploaded.",
        )

        if uploaded_file is None:
            trace = default_trace
            trace_name = "Built-in held-out test trace"
            trace_signature = "built-in-held-out-trace"
        else:
            try:
                uploaded_bytes = uploaded_file.getvalue()
                trace = validate_trace(load_uploaded_trace(uploaded_bytes))
            except Exception as exc:
                st.error(f"Could not use this CSV: {exc}", icon=":material/error:")
                st.stop()
            trace_name = uploaded_file.name
            trace_signature = hashlib.sha256(uploaded_bytes).hexdigest()

        if st.session_state.trace_signature != trace_signature:
            st.session_state.trace_signature = trace_signature
            st.session_state.event_number = 1
            st.session_state.loaded_row_marker = None

        total_events = len(trace)
        st.session_state.event_number = min(
            max(int(st.session_state.event_number), 1), total_events
        )
        st.caption(f"{trace_name} · {total_events:,} events")

        previous, event_selector, following = st.columns(
            [1, 1.35, 1], vertical_alignment="bottom"
        )
        previous.button(
            "Previous",
            icon=":material/chevron_left:",
            disabled=st.session_state.event_number <= 1,
            on_click=move_event,
            args=(-1, total_events),
            width="stretch",
        )
        event_selector.number_input(
            "Event",
            min_value=1,
            max_value=total_events,
            step=1,
            key="event_number",
        )
        following.button(
            "Next",
            icon=":material/chevron_right:",
            disabled=st.session_state.event_number >= total_events,
            on_click=move_event,
            args=(1, total_events),
            width="stretch",
        )

        event_index = int(st.session_state.event_number) - 1
        selected_trace_row = trace.iloc[event_index]
        row_marker = (trace_signature, event_index)
        if st.session_state.loaded_row_marker != row_marker:
            load_row_into_widgets(selected_trace_row, protocol_options)
            st.session_state.loaded_row_marker = row_marker

        trace_details = []
        for column, label in [
            ("alert_id", "Alert"),
            ("timestamp", "Time"),
            ("source_dataset", "Source"),
        ]:
            value = selected_trace_row.get(column)
            if value is not None and not pd.isna(value):
                trace_details.append(f"**{label}:** {value}")
        if trace_details:
            st.caption(" · ".join(trace_details))

        network_left, network_right = st.columns(2)
        with network_left:
            st.number_input(
                "Source port", min_value=0, max_value=65535, key=WIDGET_KEYS["src_port"]
            )
            st.selectbox("Protocol", protocol_options, key=WIDGET_KEYS["protocol"])
            st.number_input(
                "Forward packets",
                min_value=0,
                step=1,
                key=WIDGET_KEYS["total_fwd_packets"],
            )
            st.number_input(
                "Bytes per second",
                min_value=0.0,
                format="%.4f",
                key=WIDGET_KEYS["flow_bytes_per_sec"],
            )
            st.number_input(
                "Alerts · 1 hour",
                min_value=0,
                step=1,
                key=WIDGET_KEYS["alert_count_1h"],
            )
            st.slider("Hour", min_value=0, max_value=23, key=WIDGET_KEYS["hour_of_day"])

        with network_right:
            st.number_input(
                "Destination port",
                min_value=0,
                max_value=65535,
                key=WIDGET_KEYS["dst_port"],
            )
            st.number_input(
                "Flow duration",
                min_value=0.0,
                format="%.6f",
                key=WIDGET_KEYS["flow_duration"],
            )
            st.number_input(
                "Backward packets",
                min_value=0,
                step=1,
                key=WIDGET_KEYS["total_bwd_packets"],
            )
            st.checkbox("Repeated target", key=WIDGET_KEYS["is_repeated_target"])
            st.number_input(
                "Alerts · 24 hours",
                min_value=0,
                step=1,
                key=WIDGET_KEYS["alert_count_24h"],
            )
            st.selectbox("Day", DAY_OPTIONS, key=WIDGET_KEYS["day_of_week"])

        with st.container(horizontal=True, horizontal_alignment="distribute"):
            st.caption("Predictions update automatically after every change.")
            st.button(
                "Restore row",
                icon=":material/refresh:",
                on_click=restore_trace_row,
            )

incoming_alert = pd.DataFrame(
    [{column: st.session_state[WIDGET_KEYS[column]] for column in INPUT_COLUMNS}]
)

with output_column:
    st.subheader("All-model comparison")
    result_area = st.container()

try:
    with result_area.skeleton(height=260):
        models, scaler, label_encoder, pipeline_metadata = load_pipeline(ARTIFACT_DIR)
        predictions, probabilities = predict_with_all_models(
            incoming_alert, models, scaler, label_encoder, pipeline_metadata
        )
except Exception as exc:
    result_area.error(
        "The trained models could not be loaded or used for prediction.",
        icon=":material/error:",
    )
    result_area.exception(exc)
    st.stop()

truth_value = selected_trace_row.get("triage_decision")
has_truth = truth_value is not None and not pd.isna(truth_value)
truth = str(truth_value).strip().lower() if has_truth else None
if has_truth:
    predictions["Trace match"] = predictions["Prediction"].eq(truth).map(
        {True: "Correct", False: "Different"}
    )
else:
    predictions["Trace match"] = "Not provided"

decision_counts = predictions["Prediction"].value_counts()
consensus = str(decision_counts.index[0])
agreement = int(decision_counts.iloc[0])

with result_area:
    with st.container(horizontal=True):
        st.metric(
            "Trace label",
            truth.capitalize() if has_truth else "Not provided",
            border=True,
        )
        st.metric("Model consensus", consensus.capitalize(), border=True)
        st.metric("Agreement", f"{agreement}/{len(predictions)} models", border=True)

    model_columns = st.columns(4)
    for column, model_name in zip(model_columns, MODEL_ORDER):
        model_result = predictions.loc[predictions["Model"] == model_name].iloc[0]
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{model_name}**")
            st.metric("Decision", str(model_result["Prediction"]).capitalize())
            match_text = str(model_result["Trace match"])
            st.caption(f"{model_result['Confidence']:.1%} confidence · {match_text}")

    current_tab, benchmark_tab = st.tabs(
        ["Current event analysis", "Held-out model performance"]
    )
    with current_tab:
        comparison_table = predictions.copy()
        comparison_table["Prediction"] = comparison_table["Prediction"].str.capitalize()
        st.dataframe(
            comparison_table,
            hide_index=True,
            column_order=["Model", "Prediction", "Confidence", "Trace match"],
            column_config={
                "Confidence": st.column_config.NumberColumn(format="percent"),
            },
        )

        probability_chart = probabilities.pivot(
            index="Triage decision", columns="Model", values="Probability"
        ).reindex(columns=MODEL_ORDER)
        st.bar_chart(probability_chart, stack=False, horizontal=True, height=280)
        st.caption(
            "Each bar is the model probability for a triage class. The cards show the highest-probability class."
        )

    with benchmark_tab:
        st.caption(
            "Held-out results from the saved 30,000-event test partition. Higher is better except FPR."
        )
        st.bar_chart(
            BENCHMARK_RESULTS.set_index("Model")["Macro F1"],
            horizontal=True,
            height=240,
        )
        st.dataframe(
            BENCHMARK_RESULTS,
            hide_index=True,
            column_config={
                metric: st.column_config.NumberColumn(format="percent")
                for metric in BENCHMARK_RESULTS.columns
                if metric != "Model"
            },
        )
        st.caption(
            "XGBoost is retained as the best validated model (macro F1 88.63%, ROC-AUC 97.72%, FPR 5.13%)."
        )

with st.expander("Implementation details", icon=":material/info:"):
    st.markdown(
        "- Models: XGBoost, Random Forest, Deep Neural Network, and Logistic Regression.\n"
        "- Input: built-in held-out events or an uploaded CSV, with every feature still editable.\n"
        "- Processing: protocol grouping, one-hot alignment, log transforms, training-median imputation, and the saved scaler.\n"
        "- Reproducibility: the app uses frozen artifacts and never refits on interface data.\n"
        "- Scope: this research prototype requires validation and monitoring before operational use."
)