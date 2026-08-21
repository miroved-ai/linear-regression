from ..linear_regression import (
    download_data,
    extract,
    create_splits,
    train_model,
    test_model,
    init_root_logger,
)

if __name__ == "__main__":
    init_root_logger()
    download_data()
    extract()
    create_splits()
    train_model()
    test_model()
