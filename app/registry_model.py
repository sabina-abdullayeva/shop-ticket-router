"""Обёртка для MLflow Registry: список текстов -> список решений."""
import joblib
import mlflow.pyfunc

from app.model import predict


class RouterModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context, model_input: list[str], params=None) -> list[dict]:
        return [predict(self.bundle, text) for text in model_input]
