"""Curated educational resource catalogue for EduMind AI's Agentic AI recommender.

Contains ONLY well-known official documentation and established free learning platforms.
Never invents arbitrary URLs or claims external pages were crawled dynamically.
"""

from __future__ import annotations

CURATED_RESOURCES: dict[str, list[dict[str, str]]] = {
    "AI-301": [
        {
            "title": "scikit-learn User Guide — Supervised Learning",
            "url": "https://scikit-learn.org/stable/supervised_learning.html",
            "type": "Official Documentation",
            "focus": "Linear Regression, Decision Trees, Random Forests, Logistic Regression",
        },
        {
            "title": "scikit-learn Model Evaluation & Scoring",
            "url": "https://scikit-learn.org/stable/modules/model_evaluation.html",
            "type": "Official Documentation",
            "focus": "MAE, MSE, RMSE, R², Precision, Recall, F1, Confusion Matrix",
        },
        {
            "title": "Google Machine Learning Crash Course",
            "url": "https://developers.google.com/machine-learning/crash-course",
            "type": "Free Course",
            "focus": "Core ML intuition, generalization, overfitting, and practice exercises",
        },
    ],
    "AI-302": [
        {
            "title": "Keras Official Developer Guides",
            "url": "https://keras.io/guides/",
            "type": "Official Documentation",
            "focus": "Sequential & Functional APIs, CNNs, training loops, callbacks",
        },
        {
            "title": "TensorFlow Tutorials — Basic Classification & CNN",
            "url": "https://www.tensorflow.org/tutorials",
            "type": "Official Tutorial",
            "focus": "Image classification, MNIST, Dropout, EarlyStopping",
        },
    ],
    "DS-201": [
        {
            "title": "pandas User Guide",
            "url": "https://pandas.pydata.org/docs/user_guide/index.html",
            "type": "Official Documentation",
            "focus": "Data cleaning, groupby summaries, missing data, encoding",
        },
        {
            "title": "Seaborn Official Tutorial",
            "url": "https://seaborn.pydata.org/tutorial.html",
            "type": "Official Documentation",
            "focus": "Histograms, boxplots, correlation heatmaps, statistical plots",
        },
    ],
    "GENERAL": [
        {
            "title": "Khan Academy — Statistics & Probability",
            "url": "https://www.khanacademy.org/math/statistics-probability",
            "type": "Free Platform",
            "focus": "Mean, median, quartiles, correlation vs causation, distributions",
        },
        {
            "title": "UCI Machine Learning Repository",
            "url": "https://archive.ics.uci.edu/",
            "type": "Dataset Archive",
            "focus": "Benchmark datasets for ML/EDA practice",
        },
    ],
}
