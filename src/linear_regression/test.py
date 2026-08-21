import numpy
import pandas

import logging

from .data import TESTING_DATA_PATH
from .model import (
    SCALER_PATH,
    MODEL_WEIGHTS_PATH,
    CATEGORIES_PATH,
    apply_categories,
    apply_scaler,
    LinearModel,
    update,
    TARGET_FEATURE,
)

logger = logging.getLogger(__name__)


def main():

    testing_data = pandas.read_csv(TESTING_DATA_PATH)

    with numpy.load(CATEGORIES_PATH, allow_pickle=True) as file:
        apply_categories(testing_data, dict(file))

    with numpy.load(SCALER_PATH) as file:
        apply_scaler(testing_data, dict(file))

    with numpy.load(MODEL_WEIGHTS_PATH) as file:
        model = LinearModel(file)

    X = testing_data.drop(columns=[TARGET_FEATURE]).to_numpy(dtype=float)

    y = testing_data[TARGET_FEATURE].to_numpy(dtype=float)

    test_loss = update(model, 0, X, y, only_loss=True)

    logger.info(f"Test loss: {test_loss}")


if __name__ == "__main__":

    main()
