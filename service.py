import bentoml
import numpy as np
from bentoml.io import JSON

# Load model runner
runner = bentoml.sklearn.get("iris_model:latest").to_runner()

# Create service
svc = bentoml.Service("iris_classifier", runners=[runner])

@svc.api(input=JSON(), output=JSON())
async def predict(input_data):

    features = np.array([input_data["features"]])

    result = await runner.predict.async_run(features)

    return {"prediction": result.tolist()}