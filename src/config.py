# config.py
CONFIG = {
    # ========== Dataset DIR ==========
    "train_csv": "../multi_label_dataset/train.csv",                # Original Training Dataset
    "test_csv": "../multi_label_dataset/test.csv",                  # Original Test Dataset
    "train_cleaned_csv": "output/train_cleaned.csv",               # Generate from data_processing.py
    "test_cleaned_csv": "output/test_cleaned.csv",                 # Generate from data_processing.py
    "data_dir": "../multi_label_dataset/data",                     # Image DIR

    # ========== Image and training params ==========
    "batch_size": 32,
    "epochs": 5,
    "learning_rate": 1e-4,
    "image_size": 224,
    "num_workers": 4,
    "seed": 42,

    # ========== Model params ==========
    "model_name": "resnet34",
    "num_classes": 19,  # Num of labels

    # ========== Data visualization ==========
    "label_distribution_plot": "output/label_distribution.png",

    # ========== Data Processing ==========
    "problematic_lines": {9086, 9510, 18114, 27169},  # Special lines
}
