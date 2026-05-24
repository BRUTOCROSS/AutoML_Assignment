from pycaret.classification import load_model
import bentoml

# Load trained model
model = load_model('best_iris_model')

# Save model into BentoML
bentoml.sklearn.save_model("iris_model", model)

print("Model saved successfully in BentoML")