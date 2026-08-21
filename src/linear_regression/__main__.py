from ..linear_regression import (
    download_data,
    extract,
    create_splits,
    train_model,
    test_model,
)

if __name__ == "__main__":

    download_data()
    extract()
    create_splits()
    train_model()
    test_model()
