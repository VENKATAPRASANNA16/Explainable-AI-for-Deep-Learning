"""dashboard.py - Streamlit XAI Interactive Dashboard"""

import os
import sys
import tempfile
import streamlit as st
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "use_cases"))

st.set_page_config(
    page_title="Explainable AI Dashboard",
    page_icon="🧠",
    layout="wide"
)


@st.cache_resource
def load_modules():
    from xai_engine import XAIEngine
    from deep_model import get_model
    from healthcare_xai import generate_heart_disease_data
    from finance_xai import (
        generate_credit_risk_data,
        generate_fraud_detection_data
    )
    from government_xai import (
        generate_benefits_eligibility_data,
        generate_recidivism_data
    )

    return (
        XAIEngine,
        get_model,
        generate_heart_disease_data,
        generate_credit_risk_data,
        generate_fraud_detection_data,
        generate_benefits_eligibility_data,
        generate_recidivism_data
    )


st.sidebar.title("🧠 XAI Control Panel")

domain = st.sidebar.selectbox(
    "Domain",
    [
        "Healthcare - Heart Disease",
        "Finance - Credit Risk",
        "Finance - Fraud Detection",
        "Government - Benefits",
        "Government - Recidivism"
    ]
)

model_type = st.sidebar.selectbox(
    "Model",
    ["mlp", "cnn", "lstm", "transformer"]
)

epochs = st.sidebar.slider("Epochs", 10, 200, 60, 10)

shap_type = st.sidebar.selectbox(
    "SHAP Type",
    ["kernel", "tree", "gradient"]
)

n_explain = st.sidebar.slider("Instances to explain", 1, 10, 3)

shap_plot = st.sidebar.selectbox(
    "SHAP Plot",
    ["waterfall", "force", "summary", "bar"]
)

run_btn = st.sidebar.button(
    "Train & Explain",
    type="primary",
    use_container_width=True
)

st.title("🧠 Explainable AI Dashboard")
st.caption("Transparency | Trust | Accountability | SHAP + LIME")

overview, training, global_tab, batch_tab = st.tabs(
    ["Overview", "Train & Explain", "Global Insights", "Batch Analysis"]
)

with overview:
    c1, c2, c3 = st.columns(3)

    c1.metric("XAI Methods", "SHAP + LIME")
    c2.metric("Model Options", "4")
    c3.metric("Use Cases", "5")

    st.subheader("Supported Demonstration Domains")

    st.dataframe(
        pd.DataFrame({
            "Domain": ["Healthcare", "Finance", "Government"],
            "Example": [
                "Heart disease prediction",
                "Credit risk and fraud detection",
                "Benefits eligibility and recidivism"
            ],
            "Purpose": [
                "Understand factors affecting a prediction",
                "Investigate financial decisions",
                "Explain eligibility and risk predictions"
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "This is an educational demonstration. Predictions are not "
        "professional medical, financial, or legal advice."
    )

with training:
    if run_btn:
        try:
            (
                XAIEngine,
                get_model,
                gen_heart,
                gen_credit,
                gen_fraud,
                gen_benefits,
                gen_recid
            ) = load_modules()

            generators = {
                "Healthcare - Heart Disease": gen_heart,
                "Finance - Credit Risk": gen_credit,
                "Finance - Fraud Detection": gen_fraud,
                "Government - Benefits": gen_benefits,
                "Government - Recidivism": gen_recid
            }

            with st.spinner("Generating demonstration dataset..."):
                X, y, feature_names, class_names, scaler = (
                    generators[domain]()
                )

                from sklearn.model_selection import train_test_split

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42,
                    stratify=y if len(np.unique(y)) > 1 else None
                )

            st.success(
                f"Dataset ready: {len(X_train)} training samples, "
                f"{len(X_test)} testing samples."
            )

            with st.spinner(f"Training {model_type.upper()} model..."):
                model = get_model(
                    model_type,
                    epochs=epochs,
                    lr=5e-4,
                    verbose=False
                )

                model.fit(X_train, y_train)
                accuracy = model.score(X_test, y_test)

            st.metric("Test Accuracy", f"{accuracy * 100:.2f}%")

            with st.spinner("Preparing explainability engine..."):
                engine = XAIEngine(
                    model=model,
                    X_train=X_train,
                    feature_names=feature_names,
                    class_names=class_names,
                    shap_type=shap_type
                )

            count = min(n_explain, len(X_test))

            for idx in range(count):
                with st.spinner(f"Explaining sample {idx + 1}..."):
                    report = engine.explain(
                        X_test[idx],
                        shap_plot_type=shap_plot
                    )

                prediction = report.get("prediction", "Unknown")
                confidence = report.get("confidence", 0)

                with st.expander(
                    f"Sample {idx + 1} | {prediction} "
                    f"({confidence * 100:.1f}%)",
                    expanded=(idx == 0)
                ):
                    left, right = st.columns(2)

                    with left:
                        st.subheader("SHAP Explanation")
                        st.pyplot(
                            report["shap_figure"],
                            clear_figure=True
                        )
                        st.dataframe(
                            report["shap_importance"].head(8),
                            use_container_width=True
                        )

                    with right:
                        st.subheader("LIME Explanation")
                        st.pyplot(
                            report["lime_figure"],
                            clear_figure=True
                        )
                        st.dataframe(
                            report["lime_importance"].head(8),
                            use_container_width=True
                        )

                    st.info(report.get("narrative", "No narrative available."))

                    with tempfile.NamedTemporaryFile(
                        suffix=".html",
                        delete=False
                    ) as tmp:
                        report_path = tmp.name

                    try:
                        engine.generate_report(
                            report,
                            save_path=report_path
                        )

                        with open(report_path, "rb") as file:
                            st.download_button(
                                "Download HTML Explanation",
                                data=file.read(),
                                file_name=f"xai_report_{idx + 1}.html",
                                mime="text/html",
                                key=f"download_{idx}"
                            )
                    finally:
                        if os.path.exists(report_path):
                            os.remove(report_path)

            st.session_state["engine"] = engine
            st.session_state["X_test"] = X_test
            st.session_state["feature_names"] = feature_names

        except Exception as exc:
            st.error(f"Training or explanation failed: {exc}")
            st.exception(exc)

    else:
        st.info(
            "Choose a domain and model from the sidebar, then click "
            "'Train & Explain' to begin."
        )

with global_tab:
    if "engine" in st.session_state:
        X_test = st.session_state["X_test"]

        sample_count = st.slider(
            "Number of samples",
            1,
            len(X_test),
            min( min(50, len(X_test)), len(X_test))
        )

        if st.button("Compute Global SHAP"):
            try:
                with st.spinner("Computing global explanations..."):
                    result = st.session_state["engine"].global_explanation(
                        X_test[:sample_count]
                    )

                left, right = st.columns(2)

                with left:
                    st.subheader("Global SHAP Summary")
                    st.pyplot(
                        result["global_summary_figure"],
                        clear_figure=True
                    )

                with right:
                    st.subheader("Feature Importance")
                    st.pyplot(
                        result["global_bar_figure"],
                        clear_figure=True
                    )

                st.dataframe(
                    result["feature_importance"],
                    use_container_width=True
                )

            except Exception as exc:
                st.error(f"Global explanation failed: {exc}")
                st.exception(exc)

    else:
        st.info("Train a model first to view global explanations.")

with batch_tab:
    uploaded = st.file_uploader(
        "Upload CSV for batch analysis",
        type=["csv"]
    )

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)

            st.subheader("Dataset Preview")
            st.dataframe(df.head(), use_container_width=True)

            st.write(f"Rows: {len(df)} | Columns: {len(df.columns)}")

            if df.empty:
                st.warning("The uploaded CSV is empty.")

            elif "engine" not in st.session_state:
                st.warning("Train a model first before running batch analysis.")

            else:
                engine = st.session_state["engine"]
                feature_names = list(st.session_state["feature_names"])

                missing = [
                    name for name in feature_names
                    if name not in df.columns
                ]

                if missing:
                    st.error(
                        "The CSV is missing required feature columns: "
                        + ", ".join(missing)
                    )

                else:
                    batch_size = st.slider(
                        "Instances to explain",
                        1,
                        min(20, len(df)),
                        min(5, len(df))
                    )

                    if st.button("Run Batch XAI"):
                        try:
                            batch_df = df[feature_names].head(batch_size)

                            if not all(
                                pd.api.types.is_numeric_dtype(batch_df[col])
                                for col in batch_df.columns
                            ):
                                st.error(
                                    "All model input features must be numeric."
                                )
                            elif batch_df.isnull().any().any():
                                st.error(
                                    "The selected rows contain missing values."
                                )
                            else:
                                results = engine.batch_explain(
                                    batch_df.to_numpy(dtype="float32"),
                                    batch_size
                                )

                                output = pd.DataFrame([
                                    {
                                        "Instance": i + 1,
                                        "Prediction": r.get(
                                            "prediction", "Unknown"
                                        ),
                                        "Confidence": (
                                            f"{r.get('confidence', 0) * 100:.1f}%"
                                        )
                                    }
                                    for i, r in enumerate(results)
                                ])

                                st.subheader("Batch Explanation Results")
                                st.dataframe(
                                    output,
                                    use_container_width=True
                                )

                                st.download_button(
                                    "Download Results CSV",
                                    data=output.to_csv(index=False),
                                    file_name="xai_batch_results.csv",
                                    mime="text/csv"
                                )

                        except Exception as exc:
                            st.error(f"Batch analysis failed: {exc}")
                            st.exception(exc)

        except Exception as exc:
            st.error(f"Could not read the uploaded CSV: {exc}")
