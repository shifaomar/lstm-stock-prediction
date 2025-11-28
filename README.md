# LSTM Stock Prediction 

## Project Overview
This repository is the code for our term long CIS 4020 - Data Science project. The goal is to use historical stock data to predict future stock movement. The is a associated paper that goes long with this repository. All data, sources, results, analysis, and otherwise can be found in the paper. This README simply contains general information and how to operate the three scripts found in the repository.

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
  - Prerequisites
  - On Windows
  - On Linux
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
Note that the below steps are untested.

1. Create a virtual environment:
> python3 -m venv .venv   
2. Activate the virtual environment:
> source .venv/bin/activate   
3. Install dependencies:
> pip install -r requirements.txt   

## process.py

### Purpose
The purpose of process.py is to provide functions to easily preprocess the raw data into the desired form. It allows for flexible input and output features, window size, ane naming. While process.py is mostly used from the other scripts, it is possible to call it from the command line.

### Usage
To run the script, with the virtual environment activated, run:
> python process.py args

Required arguments:
- --name: Processed data name (unique string)
- --train_split: Train/test split ratio (float between 0 and 1)
- --window_size: Sliding window size for time-series data (positive integer)
- --features: List of base features (one or more space-separated strings from the selection provided below)
- --labels: List of target labels (one or more space-separated strings from the selection provided below)
- --stock: Stock ticker symbol (stock ticker string)

Optional arguments:
- --csvs: Flag to generate additional CSVs for verification (no value)

Available features. Feature is computed on 'close' unless otherwise indicated:
- open: Stock value at beginning of day
- high: Highest value reached during day
- low: Lowest value reached during day
- close: Stock value at end of day
- volume: Volume traded throughout day
- ma5: 5-day moving average
- ma10: 10-day moving average
- ma20: 20-day moving average
- ewma5: 5-day exponentially weighted moving average
- close_diff: Difference between current and previous close
- log_return: Log return
- close_open_diff: Difference between current close and open
- volatility5: 5-day standard deviation
- volatility10: 10-day standard deviation
- high_low_range: Difference between current high and low
- volume_change: Difference between current and prvious volume
- rsi14: 14-day relative strength index

The available stocks tickers are any tickers active between 2013 and 2018.

Example command:
> python process.py --name Temp --train_split 0.8 --window_size 5 --features open close high low volume --labels open close --stock AAPL

### Output
The script outputs the processed data to ./processed/

Four files are created:
- train.npz: Preprocessed train data arrays
- test.npz: Preprocessed test data arrays
- input_scaler.pkl: Scaler that convers raw data to input data
- output_scaler.pkl: Scaler that converts output data to raw data

In addition to these, if the --csvs flag is used, two more files are created, a train and test csv. These are to confirm the data is as expected. They are not used for anything else.

## visualize.py

### Purpose
The purpose of visualize.py is to create plots from the data either to gain and understanding of the data or to produce plots for the presentation/report.

### Usage
To run the script, with the virtual environment activated, run:
> python process.py --plot args

Below are the list of pre-implemented plot creation options:
- stock_values: Produces stock graphs outputted to ./graphs/stock_values/
- pca_scatter: Produces PCA scatter plots showing low input separation outputted to ./graphs/pca_increase_decrease/
- acf_pacf: Produces ACF and PACF plots showing feature worth outputted to ./acf_pacf/

Example command:
> python visualize.py --plot acf_pacf

### Output
Outputs mentioned above.

## train.py

### Purpose
The purpose of the train script is to easily train and test a variety of models.

### Usage
To run the script, with the virtual environment activated, run:
> python train.py --model args

Below are the list of pre-implemented model options:
- aapl_6_9_5: LSTM model on AAPL with a window size of 6, 9 features, and 5 labels.
- aapl_5_5_5: LSTM model on AAPL with a window size of 5, 5 features, and 5 labels.
- aapl_5_1_1: LSTM model on AAPL with a window size of 5, 1 features, and 1 labels.
- aapl_20_9_5: LSTM model on AAPL with a window size of 20, 9 features, and 5 labels.
- msft_6_9_5: LSTM model on MSFT with a window size of 6, 9 features, and 5 labels.

Example command:
> python train.py --model aapl_6_9_5

### Output
All trained models are output to models/

A prediction graph is generated once training is complete showing the models performance when recursively applied, saved to graphs/results/

Lastly, model details are printed to the terminal.