import pandas

import os
import logging

from .download import DATA_FILE_PATH, DATA_DIRECTORY_PATH

TRAINING_DATA_PATH = os.path.join(DATA_DIRECTORY_PATH, "train.csv")

TESTING_DATA_PATH = os.path.join(DATA_DIRECTORY_PATH, "test.csv")

logger = logging.getLogger(__name__)


def main(seed: int = 0, train_fraction: float = 0.7):

    random_state = seed

    data = pandas.read_csv(DATA_FILE_PATH)

    data = data.sample(frac=1, random_state=random_state)

    count = len(data)

    train_split = int(count * train_fraction)

    training_data = data.iloc[:train_split]

    testing_data = data.iloc[train_split:]

    os.makedirs(DATA_DIRECTORY_PATH, exist_ok=True)

    training_data.to_csv(TRAINING_DATA_PATH, index=False)

    logger.info(f"{len(training_data)} training samples saved to {TRAINING_DATA_PATH}")

    testing_data.to_csv(TESTING_DATA_PATH, index=False)

    logger.info(f"{len(testing_data)} testing samples saved to {TESTING_DATA_PATH}")


if __name__ == "__main__":
    main()
