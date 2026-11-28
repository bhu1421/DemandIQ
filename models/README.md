# Fitted pipeline

`uv run --locked python -m src.train` writes `final_pipeline.joblib`. The bundle contains the selected fitted scikit-learn pipeline, artifact schema version and run identifier. The fitted feature snapshot uses all available history through the deployment origin. The pipeline accepts the next 90 daily dates for known store-item pairs.

MLflow also preserves the earlier pipeline used for the held-out evaluation. It uses history through the validation end. Load trusted, locally built Joblib artifacts with the dependency versions in `uv.lock`.
