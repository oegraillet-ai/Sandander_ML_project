# Project Logbook: Kickstarter Success Prediction (Phase V)

**IMPORTANT NOTE:** Before running the Python files, replace the path with that of your own directory.

## 1. Data Enrichment and Feature Engineering (The v5 Evolution)
The transition to the v5 dataset marked a critical pivot in our strategy, moving from simple data cleaning to **operational feature engineering**.

*   **Campaign Duration:** Following the technical constraints of Kickstarter (1 to 60 days), we calculated the `Duration` feature (deadline minus launched). This is crucial as duration is immutable once a campaign is live.
*   **Seasonality Extraction:** We extracted `launch_month` to capture the psychological urgency and seasonal trends identified in successful crowdfunding.
*   **Logarithmic Transformation:** To handle the extreme right-skewness of financial goals (`usd_goal`), we applied a log transformation. This prevents outliers from biasing our linear and tree-based models.

## 2. Baseline Optimization (Logistic Regression v5)
Before jumping to complex models, we established a "Gold Standard" baseline using Logistic Regression to evaluate the real impact of our new features.

*   **Pipeline Architecture:** We used a `ColumnTransformer` to encapsulate all preprocessing (Log-scaling for goals, Standard scaling for Duration, and One-Hot Encoding for categories).
*   **Hyperparameter Tuning:** Through `GridSearchCV`, we optimized the regularization strength (`C`). The best model selected `C: 100`, indicating a preference for low regularization given the strong signals from our enriched features.
*   **Performance:** The optimized baseline reached an **F1-Score of 0.6147**, significantly outperforming the Naive Predictor's F-beta of 0.4586.

## 3. Transition to Ensemble Methods: XGBoost
To capture non-linear relationships and interactions (e.g., how the goal impact varies by category), we implemented **XGBoost**.

*   **Initial Challenge:** The first XGBoost run showed high precision but low recall (0.53). This was due to the model favoring the majority class (failed projects).
*   **Strategic Pivot (scale_pos_weight):** Aligning with the **"All-or-Nothing"** dynamic, where false positives carry low financial risk due to fund integrity, we adjusted the `scale_pos_weight` to ~1.47.
*   **Outcome:** This adjustment successfully pushed the **Recall to 0.72**, resulting in our most effective model for business operations, with a balanced **F1-Score of 0.65** in training.

## 4. Comparative Boosting: AdaBoost Implementation
To validate if other boosting architectures could improve results, we implemented **AdaBoost** as a comparative ensemble.

*   **Methodology:** Using the same v5 pipeline, we tuned `n_estimators` and `learning_rate`.
*   **Result:** AdaBoost showed extreme stability (F1 of 0.5672 in test vs 0.5683 in CV) but proved to be too "cautious," with a lower recall than XGBoost. This comparison solidified **XGBoost Balanced** as the champion model for this specific dataset.

## 5. Final Evaluation and Integrity Protocol
To ensure the model is ready for production, we followed a strict evaluation protocol.

*   **Safety via Pipelines:** All evaluations were performed using `joblib` pipelines, ensuring that the test data was scaled and transformed using training statistics only, preventing **data leakage**.
*   **Visual Metrics:** We generated **Confusion Matrices** and **ROC Curves** for each model to visualize the trade-off between "catching winners" (Recall) and "avoiding false alarms" (Precision).
