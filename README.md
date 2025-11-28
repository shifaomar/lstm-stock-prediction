# LSTM Stock Prediction 

## Project Overview
This repository is the code for our term long CIS 4050 - Data Science project. The goal is to use historical stock data to predict future stock movement. The is a associated paper that goes long with this repository. All data, sources, results, analysis, and otherwise can be found in the paper. This README simply contains general information and how to operate the three scripts found in the repository.

## Authors/Contributors
- Ben Hellinga
- Shifa Sheikh
- Muhammad Ali
- Cooper Gidge
- Derek Duong

## Date
- Project Start Date: October 23 2025
- Last Updated: November 28, 2025

## Table of Contents
- Project Overview
- Authors/Contributors
- Date
- Table of Contents
- Installation and Setup
- process.py
  - Purpose
  - Usage
  - Output
- visualize.py
  - Purpose
  - Usage
  - Output
- train.py
  - Purpose
  - Usage
  - Output

## Prerequisites
- Python 3.8 or higher
- Operating System: Tested on Windows; may work on macOS/Linux with minor adjustments (e.g., virtual environment activation commands)
- Required libraries: Listed in requirements.txt (e.g., numpy, pandas, matplotlib, scikit-learn, joblib, argparse)
- Data Files: Stock data CSVs or APIs (e.g., for AAPL, MSFT) – ensure they are placed in the appropriate directory (e.g., data/)

[If your project uses external data sources like Yahoo Finance API or local CSVs, mention them here.]

## Installation and Setup

### Prerequisites
- Python 3.8 or higher
- Operating System: Tested on Windows. May work on macOS/Linux with minor adjustments.
- Required libraries: Listed in requirements.txt
- Data Files: Ensure data/S&P 500 stock data/all_stocks_5yr.csv exists

To set up the project environment:

### On Windows
1. Create a virtual environment:
> python3 -m venv .venv   
2. Activate the virtual environment:
> .venv/Scripts/activate   
3. Install dependencies:
> pip install -r requirements.txt   

### On Linux
1. Create a virtual environment:
> python3 -m venv .venv   
2. Activate the virtual environment:
> source .venv/bin/activate   
3. Install dependencies:
> pip install -r requirements.txt   

[Deactivate the environment when done: deactivate]

If you encounter issues with package installations, ensure your Python version matches the prerequisites. You may need to upgrade pip: pip install --upgrade pip.

## Usage
This project consists of several scripts for data processing, model training, and visualization. Run them from the command line after activating the virtual environment.

### process.py
#### Description
This script processes stock data, applies feature engineering (e.g., selecting features like volatility), splits data into train/test sets, and prepares it for model training (e.g., in LSTM-ready format). It saves processed data as NPZ files and optionally CSVs for verification.

#### Inputs (Command-Line Arguments)
- --name: Processed data name (required, string, e.g., "pca_scatter_plot")
- --train_split: Train/test split ratio (required, float, e.g., 0.8)
- --window_size: Sliding window size for time-series data (required, int, e.g., 10)
- --features: List of base features (required, one or more strings, e.g., "volatility5"). Available features: [List your FEATURES constant here, e.g., open, high, low, close, volume, etc.]
- --labels: List of target labels (required, one or more strings, e.g., "close_diff")
- --stock: Stock ticker symbol (required, string, e.g., "AAPL" or "MSFT")
- --csvs: Flag to generate additional CSVs for verification (optional, no value needed)

Example command:
 python process.py --name pca_scatter_plot --train_split 0.8 --window_size 10 --features volatility5 --labels close_diff --stock AAPL --csvs 

#### Outputs
- NPZ files in processed/{name}/ (e.g., train.npz containing X and y arrays)
- Pickle file: output_scaler.pkl for scaling labels
- Optional CSVs: For manual verification of processed data

### train.py
#### Description
This script trains predefined machine learning models (e.g., LSTM variants) on processed stock data. Models are configured for specific stocks, window sizes, features, and labels (e.g., AAPL with 6-window, 9 features, 5 labels). It uses a dictionary to map model names to training functions.

#### Inputs (Command-Line Arguments)
- --model: List of models to train (one or more, choices from predefined keys like "aapl_6_9_5", "aapl_5_5_5", etc.)

Example command:
 python train.py --model aapl_6_9_5 msft_6_9_5 

#### Outputs
- Trained model files (e.g., in models/ directory, such as HDF5 or Pickle files)
- Training logs or metrics (e.g., accuracy, loss curves saved as images or text files)
- [Add specifics if your training functions output evaluation reports or predictions]

### visualize.py
#### Description
This script generates various plots for data understanding, analysis, or reporting. It includes functions for stock value plots, PCA scatter plots (2D/3D with color-coding for price increase/decrease), ACF/PACF plots, and more. The PCA function supports multiple features by looping over them.

#### Inputs (Command-Line Arguments)
- --plot: List of plots to generate (one or more, choices like "stock_values", "pca_scatter", "acf_pacf")

Example command:
 python visualize.py --plot pca_scatter acf_pacf 

#### Outputs
- Image files in graphs/ subdirectories (e.g., graphs/pca_increase_decrease/2d_volatility5.png, 3d_volatility5.png)
- [For other plots: e.g., line charts for stock values, autocorrelation plots]

## Output Explanation
- Processed Data (from process.py): NPZ files contain X (input features, shaped as [samples, window_size, num_features]) and y (labels). Scaled using MinMaxScaler or similar; inverse transform to get real values.
- Models (from train.py): Saved models can be loaded for inference. Metrics like MSE or accuracy are logged during training.
- Visualizations (from visualize.py):
  - PCA Scatter Plots: 2D/3D projections of features; red points indicate price decrease, green for increase.
  - Stock Values: Time-series plots of stock prices.
  - ACF/PACF: Autocorrelation plots for stationarity checks in time-series data.
- Directories:
  - processed/: Data files
  - graphs/: Plot images
  - models/: Trained models (if implemented)
- Logs: Check console output or log files for errors/warnings.

## Data Sources
[Describe where data comes from, e.g., "Stock data fetched from Yahoo Finance API or local CSVs in data/ directory. Ensure API keys are set if needed."]

## Methodology
[Outline the approach: e.g., "Data is windowed for time-series, features like volatility are computed, PCA reduces dimensions, LSTM models predict price differences." Include equations or pseudocode if relevant.]

## Results and Analysis
[Placeholder for summarizing findings: e.g., "Model accuracy, PCA explained variance, etc. Include references to generated plots."]

## Troubleshooting
- ModuleNotFoundError: Ensure all dependencies are installed via requirements.txt.
- File Not Found: Verify data CSVs exist and paths are correct.
- Argument Errors: Use --help with each script for usage details.
- Memory Issues: Reduce window_size or dataset size for large stocks.
- [Add platform-specific issues, e.g., Windows path slashes.]

## Contributing
[If open for contributions: "Fork the repo, create a branch, submit a pull request." Otherwise: "This is a student project; contributions not expected."]

## License
[Choose one, e.g., MIT License. Add LICENSE file to repo.]

## Acknowledgments
[Thank mentors, libraries, or data providers, e.g., "Thanks to scikit-learn for PCA implementation."]