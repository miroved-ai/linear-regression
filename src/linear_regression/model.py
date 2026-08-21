import numpy
import pandas
import numpy.random as np_random

import os
import logging
from typing import TypedDict

from .data import TRAINING_DATA_PATH, DATA_DIRECTORY_PATH

MODEL_WEIGHTS_PATH = os.path.join(DATA_DIRECTORY_PATH, "linear-model-weights.npz")

CATEGORIES_PATH = os.path.join(DATA_DIRECTORY_PATH, "categories.npz")

SCALER_PATH = os.path.join(DATA_DIRECTORY_PATH, "scaler.npz")

CATEGORICAL_FEATURES: list[str] = ["Extracurricular Activities"]

CONTINUOUS_FEATURES: list[str] = [
    "Hours Studied",
    "Previous Scores",
    "Sleep Hours",
    "Sample Question Papers Practiced",
]

TARGET_FEATURE: str = "Performance Index"

logger = logging.getLogger(__name__)


def table_analysis(df: pandas.DataFrame) -> None:

    print(df)
    print(df.describe())
    df.info()

    for column in df.columns:

        unique_values = df[column].unique()

        if len(unique_values) >= 7:
            print(
                "Column:", column, "||", "Number of unique values:", len(unique_values)
            )
        else:
            print(
                "Column:",
                column,
                "||",
                "Number of unique values:",
                unique_values.tolist(),
            )


def get_categories(
    df: pandas.DataFrame, features: list[str]
) -> dict[str, numpy.ndarray]:
    return {feature: df[feature].unique() for feature in features}


def apply_categories(
    df: pandas.DataFrame, categories: dict[str, numpy.ndarray]
) -> None:
    for feature in categories:

        classes = categories[feature]

        for index, variable_class in enumerate(classes.tolist()):
            if index == 0:
                continue

            dummy_feature = "_".join([feature, str(variable_class)])

            df[dummy_feature] = df[feature].map(
                lambda x: 1 if x == variable_class else 0
            )

    df.drop(columns=list(categories), inplace=True)


def get_scaler(df: pandas.DataFrame, features: list[str]) -> dict[str, numpy.ndarray]:
    EPSILON = 1e-4

    means = df[features].mean(axis=0).to_numpy(dtype=float)

    standard_deviations = (
        df[features].std(axis=0, ddof=0).to_numpy(dtype=float) + EPSILON
    )

    return {
        "features": numpy.array(features, dtype=str),
        "means": means,
        "std": standard_deviations,
    }


def apply_scaler(df: pandas.DataFrame, scaler: dict[str, numpy.ndarray]) -> None:

    features = scaler["features"]

    means = pandas.Series(index=features, data=scaler["means"])

    standard_deviations = pandas.Series(index=features, data=scaler["std"])

    df[features] = (df[features] - means).div(standard_deviations)


class LinearModel(TypedDict):
    weights: numpy.ndarray
    bias: numpy.ndarray


def predict(model: LinearModel, input: numpy.ndarray) -> numpy.ndarray:
    n = input.shape[0]
    return (
        input.dot(model["weights"], out=numpy.zeros((n, 1), dtype=float))
        + model["bias"]
    )


def init_model(
    features: int, generator: np_random.Generator | None = None
) -> LinearModel:

    generator = generator if generator is not None else np_random.default_rng()
    model: LinearModel = {
        "weights": generator.standard_normal((features, 1), dtype=float),
        "bias": numpy.zeros((1, 1), dtype=float),
    }
    return model


def update(
    model: LinearModel,
    learning_rate: float,
    X: numpy.ndarray,
    y: numpy.ndarray,
    only_loss: bool = False,
) -> float:
    n = X.shape[0]
    m = X.shape[1]
    residuals = predict(model, X) - y[:, numpy.newaxis]
    loss: float = residuals.T.dot(
        residuals, out=numpy.zeros((1, 1), dtype=float)
    ).item() / (2 * n)

    if only_loss:
        return loss

    model["weights"] = model["weights"] - (learning_rate / n) * X.T.dot(
        residuals, out=numpy.zeros((m, 1), dtype=float)
    )
    model["bias"] = model["bias"] - (learning_rate / n) * numpy.sum(
        residuals, axis=0, dtype=float
    )

    return loss


def main(seed: int = 0, learning_rate: float = 0.05, number_of_epochs: int = 1000):

    training_data = pandas.read_csv(TRAINING_DATA_PATH)

    categories = get_categories(training_data, CATEGORICAL_FEATURES)

    numpy.savez_compressed(CATEGORIES_PATH, **categories)  # type: ignore

    apply_categories(training_data, categories)

    scaler = get_scaler(training_data, CONTINUOUS_FEATURES)

    numpy.savez_compressed(SCALER_PATH, **scaler)  # type: ignore

    apply_scaler(training_data, scaler)

    X = training_data.drop(columns=[TARGET_FEATURE]).to_numpy(dtype=float)

    y = training_data[TARGET_FEATURE].to_numpy(dtype=float)

    generator = np_random.default_rng(seed=seed)
    model = init_model(X.shape[1], generator)

    for epoch in range(1, number_of_epochs + 1):

        loss = update(model, learning_rate, X, y)

        if epoch % 100 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch} || Training loss: {loss}")

    final_loss = update(model, learning_rate, X, y, only_loss=True)

    logger.info(f"Final Training Loss: {final_loss}")

    numpy.savez_compressed(MODEL_WEIGHTS_PATH, **model)  # type: ignore


if __name__ == "__main__":
    main()
