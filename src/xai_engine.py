"""
xai_engine.py - Core Explainable AI Engine
Unified SHAP + LIME explainability for tabular classification.
Handles old and new SHAP output formats, including binary classifiers.
"""
import base64
import io
import warnings
from typing import Any, Dict, List, Optional

import lime
import lime.lime_image
import lime.lime_tabular
import lime.lime_text
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from loguru import logger

warnings.filterwarnings("ignore")


class BaseExplainer:
    def __init__(self, model: Any, feature_names: Optional[List[str]] = None):
        self.model = model
        self.feature_names = feature_names
        logger.info(f"Initialized {self.__class__.__name__}")

    def explain(self, X: np.ndarray, **kwargs) -> Dict:
        raise NotImplementedError

    def plot(self, explanation: Dict, **kwargs):
        raise NotImplementedError


class SHAPExplainer(BaseExplainer):
    EXPLAINER_MAP = {
        "tree": shap.TreeExplainer,
        "deep": shap.DeepExplainer,
        "kernel": shap.KernelExplainer,
        "gradient": shap.GradientExplainer,
    }

    def __init__(self, model, background_data=None, explainer_type="kernel",
                 feature_names=None):
        super().__init__(model, feature_names)
        self.background_data = (np.asarray(background_data)
                                if background_data is not None else None)
        self.explainer_type = explainer_type
        self._explainer = None
        self._build_explainer()

    def _build_explainer(self):
        logger.info(f"Building SHAP {self.explainer_type} explainer...")
        cls = self.EXPLAINER_MAP.get(self.explainer_type)
        if cls is None:
            raise ValueError(f"Unknown explainer type: {self.explainer_type}")

        if self.explainer_type in ("deep", "gradient"):
            self._explainer = cls(self.model, self.background_data)
        elif self.explainer_type == "kernel":
            predict_fn = (self.model.predict_proba
                          if hasattr(self.model, "predict_proba")
                          else self.model.predict)
            if self.background_data is None:
                raise ValueError("Kernel SHAP requires background_data.")
            background = shap.kmeans(
                self.background_data, min(50, len(self.background_data))
            ) if len(self.background_data) > 1 else self.background_data
            self._explainer = cls(predict_fn, background)
        else:
            self._explainer = cls(self.model)

    def explain(self, X, **kwargs):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        logger.info(f"Computing SHAP values for {len(X)} samples...")
        return {
            "shap_values": self._explainer.shap_values(X, **kwargs),
            "expected_value": self._explainer.expected_value,
            "X": X,
            "feature_names": self.feature_names,
        }

    @staticmethod
    def _class_values(shap_values, class_index=1):
        values = shap_values
        if isinstance(values, list):
            values = values[min(class_index, len(values) - 1)]
        values = np.asarray(values)
        # SHAP >= 0.45 commonly returns (samples, features, classes).
        if values.ndim == 3:
            values = values[:, :, min(class_index, values.shape[-1] - 1)]
        return values

    @staticmethod
    def _base_value(expected_value, class_index=1):
        base = np.asarray(expected_value)
        if base.ndim == 0:
            return float(base)
        base = base.reshape(-1)
        return float(base[min(class_index, len(base) - 1)])

    def plot(self, explanation, plot_type="summary", **kwargs):
        X = np.asarray(explanation["X"])
        feat = explanation.get("feature_names") or [
            f"feature_{i}" for i in range(X.shape[1])
        ]
        df_X = pd.DataFrame(X, columns=feat)
        class_index = int(kwargs.get("class_index", 1))
        values = self._class_values(explanation["shap_values"], class_index)

        if plot_type in ("waterfall", "force"):
            values = np.asarray(values)
            row = values if values.ndim == 1 else values[0]
            row = np.asarray(row).reshape(-1)
            data = X[0].reshape(-1)
            n = min(len(row), len(data), len(feat))
            row, data, names = row[:n], data[:n], list(feat)[:n]
            base = self._base_value(explanation["expected_value"], class_index)
            plt.figure(figsize=(12, 6))
            if plot_type == "waterfall":
                exp = shap.Explanation(
                    values=row, base_values=base, data=data, feature_names=names
                )
                shap.plots.waterfall(exp, show=False)
            else:
                shap.plots.force(
                    base, row, data, feature_names=names,
                    matplotlib=True, show=False
                )
        elif plot_type == "summary":
            plt.figure(figsize=(12, 6))
            shap.summary_plot(values, df_X, show=False)
        elif plot_type == "bar":
            plt.figure(figsize=(12, 6))
            shap.summary_plot(values, df_X, plot_type="bar", show=False)
        else:
            raise ValueError(f"Unsupported SHAP plot type: {plot_type}")
        plt.tight_layout()
        return plt.gcf()

    def get_feature_importance(self, explanation):
        values = np.asarray(self._class_values(
            explanation["shap_values"], class_index=1
        ))
        mean_abs = np.abs(values) if values.ndim == 1 else np.abs(values).mean(axis=0)
        names = explanation.get("feature_names") or [
            f"feature_{i}" for i in range(len(mean_abs))
        ]
        n = min(len(names), len(mean_abs))
        return pd.DataFrame({
            "feature": list(names)[:n], "importance": mean_abs[:n]
        }).sort_values("importance", ascending=False).reset_index(drop=True)


class LIMEExplainer(BaseExplainer):
    def __init__(self, model, training_data=None, feature_names=None,
                 class_names=None, mode="tabular", categorical_features=None):
        super().__init__(model, feature_names)
        self.training_data = (np.asarray(training_data)
                              if training_data is not None else None)
        self.class_names = class_names
        self.mode = mode
        self.categorical_features = categorical_features or []
        self._explainer = None
        self._build_explainer()

    def _build_explainer(self):
        logger.info(f"Building LIME {self.mode} explainer...")
        if self.mode == "tabular":
            if self.training_data is None:
                raise ValueError("LIME tabular mode requires training_data.")
            self._explainer = lime.lime_tabular.LimeTabularExplainer(
                training_data=self.training_data,
                feature_names=self.feature_names,
                class_names=self.class_names,
                categorical_features=self.categorical_features,
                mode="classification", random_state=42,
            )
        elif self.mode == "image":
            self._explainer = lime.lime_image.LimeImageExplainer(random_state=42)
        elif self.mode == "text":
            self._explainer = lime.lime_text.LimeTextExplainer(
                class_names=self.class_names, random_state=42
            )
        else:
            raise ValueError(f"Unsupported LIME mode: {self.mode}")

    def explain(self, X, num_features=10, num_samples=1000, **kwargs):
        logger.info(f"Generating LIME {self.mode} explanation...")
        predict_fn = (self.model.predict_proba
                      if hasattr(self.model, "predict_proba")
                      else self.model.predict)
        if self.mode == "tabular":
            exp = self._explainer.explain_instance(
                np.asarray(X).reshape(-1), predict_fn,
                num_features=num_features, num_samples=num_samples, **kwargs
            )
        elif self.mode == "image":
            exp = self._explainer.explain_instance(
                X, predict_fn, top_labels=1, num_samples=num_samples, **kwargs
            )
        else:
            exp = self._explainer.explain_instance(
                X, predict_fn, num_features=num_features, **kwargs
            )
        return {"lime_exp": exp, "mode": self.mode}

    def plot(self, explanation, **kwargs):
        fig = explanation["lime_exp"].as_pyplot_figure()
        fig.tight_layout()
        return fig

    def get_feature_importance(self, explanation):
        df = pd.DataFrame(
            explanation["lime_exp"].as_list(),
            columns=["feature", "importance"]
        )
        df["abs_importance"] = df["importance"].abs()
        return df.sort_values(
            "abs_importance", ascending=False
        ).reset_index(drop=True)


class XAIEngine:
    def __init__(self, model, X_train, feature_names=None, class_names=None,
                 shap_type="kernel", task="classification"):
        self.model = model
        self.X_train = np.asarray(X_train)
        self.feature_names = feature_names
        self.class_names = class_names
        self.task = task
        logger.info("Initialising XAI Engine with SHAP + LIME...")
        self.shap_explainer = SHAPExplainer(
            model, self.X_train, shap_type, feature_names
        )
        self.lime_explainer = LIMEExplainer(
            model, self.X_train, feature_names, class_names, mode="tabular"
        )

    def explain(self, X_instance, shap_plot_type="waterfall",
                num_lime_features=10):
        X_instance = np.asarray(X_instance).reshape(-1)
        X_2d = X_instance.reshape(1, -1)
        if hasattr(self.model, "predict_proba"):
            proba = np.asarray(self.model.predict_proba(X_2d))[0]
            pred_class = int(np.argmax(proba))
            confidence = float(np.max(proba))
        else:
            pred_val = float(np.asarray(self.model.predict(X_2d)).reshape(-1)[0])
            pred_class = int(pred_val > 0.5)
            confidence = pred_val

        label = (self.class_names[pred_class]
                 if self.class_names and pred_class < len(self.class_names)
                 else str(pred_class))
        logger.info(f"Prediction: {label} (confidence={confidence:.3f})")

        shap_exp = self.shap_explainer.explain(X_2d)
        shap_fig = self.shap_explainer.plot(
            shap_exp, plot_type=shap_plot_type, class_index=pred_class
        )
        shap_importance = self.shap_explainer.get_feature_importance(shap_exp)
        lime_exp = self.lime_explainer.explain(
            X_instance, num_features=num_lime_features
        )
        lime_fig = self.lime_explainer.plot(lime_exp)
        lime_importance = self.lime_explainer.get_feature_importance(lime_exp)
        narrative = self._generate_narrative(
            label, confidence, shap_importance, lime_importance
        )
        return {
            "prediction": label,
            "predicted_class_index": pred_class,
            "confidence": confidence,
            "shap_explanation": shap_exp,
            "shap_figure": shap_fig,
            "shap_importance": shap_importance,
            "lime_explanation": lime_exp,
            "lime_figure": lime_fig,
            "lime_importance": lime_importance,
            "narrative": narrative,
        }

    def _generate_narrative(self, prediction, confidence, shap_df, lime_df):
        top_shap = shap_df.head(3)["feature"].tolist()
        top_lime = lime_df.head(3)["feature"].tolist()
        overlap = sorted(set(top_shap) & set(top_lime))
        shared = ", ".join(overlap) if overlap else "no exact feature overlap"
        return (
            f"The model predicted '{prediction}' with {confidence * 100:.1f}% confidence.\n\n"
            f"[SHAP] Most influential features: {', '.join(top_shap)}.\n"
            "SHAP estimates each feature's contribution to the model output.\n\n"
            f"[LIME] Locally important factors: {', '.join(top_lime)}.\n"
            "LIME approximates the model locally with an interpretable model.\n\n"
            f"Shared top features: {shared}."
        )

    def batch_explain(self, X, n_samples=5):
        X = np.asarray(X)
        return [self.explain(X[i]) for i in range(min(n_samples, len(X)))]

    def global_explanation(self, X):
        logger.info("Computing global SHAP explanation...")
        shap_exp = self.shap_explainer.explain(np.asarray(X))
        summary_fig = self.shap_explainer.plot(shap_exp, plot_type="summary")
        bar_fig = self.shap_explainer.plot(shap_exp, plot_type="bar")
        importance = self.shap_explainer.get_feature_importance(shap_exp)
        return {
            "shap_values": shap_exp["shap_values"],
            "global_summary_figure": summary_fig,
            "global_bar_figure": bar_fig,
            "feature_importance": importance,
        }

    def generate_report(self, explanation, save_path="xai_report.html"):
        def fig_to_b64(fig):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
            buf.seek(0)
            return base64.b64encode(buf.read()).decode("utf-8")

        shap_b64 = fig_to_b64(explanation["shap_figure"])
        lime_b64 = fig_to_b64(explanation["lime_figure"])
        shap_table = explanation["shap_importance"].head(10).to_html(index=False)
        lime_table = explanation["lime_importance"].head(10).to_html(index=False)
        html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>XAI Report</title>
<style>
body{{font-family:Segoe UI,sans-serif;background:#0d1117;color:#c9d1d9;max-width:1100px;margin:auto;padding:2rem}}
h1{{color:#58a6ff;border-bottom:2px solid #21262d;padding-bottom:.5rem}}
h2{{color:#79c0ff;margin-top:2rem}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:1.5rem;margin:1rem 0}}
table{{width:100%;border-collapse:collapse;font-size:.85rem}}
th{{background:#21262d;padding:.5rem;text-align:left}}
td{{border-bottom:1px solid #30363d;padding:.4rem}}
img{{max-width:100%;border-radius:6px;margin:1rem 0}}
pre{{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:1rem;white-space:pre-wrap}}
</style></head><body>
<h1>Explainable AI Report</h1>
<div class="card"><h2>Prediction Summary</h2>
<p>Prediction: {explanation['prediction']}</p>
<p>Confidence: {explanation['confidence'] * 100:.1f}%</p></div>
<div class="card"><h2>Plain-Language Explanation</h2>
<pre>{explanation['narrative']}</pre></div>
<div class="card"><h2>SHAP Explanation</h2>
<img src="data:image/png;base64,{shap_b64}" alt="SHAP Plot">
<h3>Top SHAP Features</h3>{shap_table}</div>
<div class="card"><h2>LIME Explanation</h2>
<img src="data:image/png;base64,{lime_b64}" alt="LIME Plot">
<h3>Top LIME Features</h3>{lime_table}</div>
</body></html>"""
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(html)
        logger.success(f"XAI report saved to {save_path}")
        return save_path
