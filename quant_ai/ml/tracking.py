"""Optional MLflow tracking: local SQLite or explicitly provided tracking URI."""
import json
from pathlib import Path
import tempfile


class MLflowTracker:
    def __init__(self,uri,experiment="quant-module04",artifact_location=None):
        from mlflow.tracking import MlflowClient
        self.client=MlflowClient(tracking_uri=uri)
        exp=self.client.get_experiment_by_name(experiment)
        self.experiment_id=exp.experiment_id if exp else self.client.create_experiment(experiment,artifact_location=artifact_location)

    def log(self,manifest,metrics,artifact_path=None,explanation=None):
        run=self.client.create_run(self.experiment_id,tags={"model_id":manifest["model_id"],"feature_run_id":manifest["feature_run_id"]})
        rid=run.info.run_id
        try:
            for k,v in manifest["spec"].items():
                self.client.log_param(rid,k,json.dumps(v))
            for k in ("training_cutoff","test_start","test_end","device_used","research_only","fold"):
                self.client.log_param(rid,k,str(manifest[k]))
            for k,v in metrics.items():
                if isinstance(v,(int,float)): self.client.log_metric(rid,k,float(v))
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/"manifest.json"; path.write_text(json.dumps(manifest,indent=2))
                self.client.log_artifact(rid,str(path))
                if explanation is not None:
                    p=Path(temp)/"shap.json"; p.write_text(json.dumps(explanation,allow_nan=False))
                    self.client.log_artifact(rid,str(p))
            if artifact_path is not None:
                self.client.log_artifact(rid,str(artifact_path),"checkpoint")
            self.client.set_terminated(rid,"FINISHED")
        except Exception:
            self.client.set_terminated(rid,"FAILED")
            raise
        return rid
