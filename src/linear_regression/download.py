import os
import zipfile
import logging
import urllib.request as request

DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/nikhil7280/student-performance-multiple-linear-regression"

WORKSPACE_DIRECTORY_PATH = os.path.join(os.path.dirname(__file__), "..", "..")

DATA_DIRECTORY_PATH = os.path.join(WORKSPACE_DIRECTORY_PATH, ".data")

DATA_DESTINATION_PATH = os.path.join(
    DATA_DIRECTORY_PATH, "student-performance-multiple-linear-regression.zip"
)

DATA_FILE_PATH = os.path.join(DATA_DIRECTORY_PATH, "Student_Performance.csv")

logger = logging.getLogger(__name__)


def download():

    if not os.path.exists(DATA_DIRECTORY_PATH):
        logger.info(f"Creating data directory: {DATA_DIRECTORY_PATH}")
        os.mkdir(DATA_DIRECTORY_PATH)

    if os.path.exists(DATA_DESTINATION_PATH):
        logger.info(f"Data already downloaded at: {DATA_DESTINATION_PATH}")
        return

    logger.info("Downloading data...")
    request.urlretrieve(DATA_URL, DATA_DESTINATION_PATH)
    logger.info(f"Downloaded data to {DATA_DESTINATION_PATH}")


def extract():

    assert os.path.exists(DATA_DESTINATION_PATH)

    with zipfile.ZipFile(DATA_DESTINATION_PATH, "r") as file:
        file.extractall(DATA_DIRECTORY_PATH)
        logger.info(f"Extracted data to {DATA_DIRECTORY_PATH}")


if __name__ == "__main__":
    download()
    extract()
