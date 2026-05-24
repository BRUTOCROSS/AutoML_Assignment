import mlflow
from pycaret.datasets import get_data
from pycaret.classification import *

# Set MLflow experiment
mlflow.set_experiment("Iris_Classification")

# Load dataset
data = get_data('iris')

# Start MLflow run
with mlflow.start_run():

    # Setup AutoML
    clf = setup(
        data=data,
        target='species',
        session_id=123,
        verbose=False,
        log_experiment=True,
        experiment_name="Iris_Classification"
    )

    # Compare models
    best_model = compare_models()

    # Save best model
    save_model(best_model, 'best_iris_model')

    print("Training and MLflow logging completed!")