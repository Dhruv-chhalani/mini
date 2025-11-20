
# Fire Type Classification System

This project is a complete Python implementation of a Fire Type Classification System. It uses synthetic MODIS fire data to train a Random Forest model that classifies fires into three types: **Vegetation Fire**, **Static Land Source**, and **Offshore Fire**. The system includes a data generator, a model trainer, and an interactive Streamlit web application for real-time predictions.

## Project Structure

```
.
├── app.py                  # The Streamlit web application
├── generate_data.py        # Script to generate synthetic fire data
├── train_model.py          # Script to train the classification models
├── fire_data_imbalanced.csv # Imbalanced dataset (generated)
├── fire_data_balanced.csv   # Balanced dataset (generated)
├── original_model.pkl      # Model trained on imbalanced data (generated)
├── balanced_model.pkl      # Model trained on balanced data (generated)
├── original_model_scaler.pkl # Scaler for the original model (generated)
├── balanced_model_scaler.pkl # Scaler for the balanced model (generated)
├── confusion_matrix_original_model.png # Confusion matrix for original model
├── confusion_matrix_balanced_model.png # Confusion matrix for balanced model
├── feature_importance_original_model.png # Feature importance for original model
├── feature_importance_balanced_model.png # Feature importance for balanced model
└── README.md               # This file
```

## Fire Type Characteristics

The synthetic data is generated based on the following characteristics:

| Feature              | Vegetation Fire | Static Land Source | Offshore Fire |
|----------------------|-----------------|--------------------|---------------|
| **FRP (MW)**         | ~25             | ~5                 | ~35           |
| **Brightness (K)**   | ~320            | ~305               | ~330          |
| **Confidence (%)**   | High (~80)      | Low (~50)          | Very High (~90)|
| **Acquisition Time** | Daytime         | Nighttime          | Variable      |

## How to Run the System

Follow these steps to run the complete system from data generation to interactive prediction.

### 1. Install Dependencies

First, ensure you have Python installed. Then, install the required libraries using pip:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn streamlit
```

### 2. Generate the Datasets

Run the data generator script. This will create two CSV files: `fire_data_imbalanced.csv` and `fire_data_balanced.csv`.

```bash
python generate_data.py
```

### 3. Train the Models

Next, run the training script. This will train two Random Forest models (one on each dataset), save the model files (`.pkl`), and generate evaluation plots (`.png`).

```bash
python train_model.py
```

### 4. Launch the Streamlit App

Finally, launch the interactive web application:

```bash
streamlit run app.py
```

This will open a new tab in your web browser where you can interact with the models, input custom data, and see live predictions.

## Troubleshooting

- **`command not found: streamlit`**: If your shell doesn't recognize the `streamlit` command, you can also run it as a Python module: `python -m streamlit run app.py`.
- **File Not Found Errors**: Make sure you are running the commands from the root directory of the project where the Python scripts are located.

