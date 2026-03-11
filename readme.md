# Stock Price Prediction with RNN and LSTM

A comparison of a Vanilla Recurrent Neural Network (RNN) and a Long Short-Term Memory (LSTM) network for predicting the next day's closing price of a publicly traded stock (AAPL).

## Overview

This project implements and compares two sequence models to forecast stock prices using historical closing price data. The goal is to highlight the differences in performance between a simple RNN and an LSTM when dealing with financial time series data.

## Project Structure

The notebook is divided into two main parts:

**Part 1 - Data Preparation and Preprocessing**
- Downloads 10 years of historical AAPL data using the yfinance API
- Normalizes closing prices to the [0, 1] range using MinMaxScaler
- Creates supervised sequences with a 63-day lookback window (approximately 3 months of trading)
- Splits data into 80% training and 20% test sets
- Reshapes input into (samples, timesteps, features) format required by PyTorch

**Part 2 - Model Implementation and Training**
- Implements a Vanilla RNN with a single recurrent layer and a fully connected output layer
- Implements an LSTM with configurable layers and dropout regularization
- Trains both models using MSE loss and the Adam optimizer with gradient clipping
- Evaluates performance using RMSE, MAE, and MAPE on the test set

## Requirements

```
torch
numpy
pandas
scikit-learn
yfinance
matplotlib
```

Install dependencies with:

```
pip install torch numpy pandas scikit-learn yfinance matplotlib
```

## How to Run

1. Clone the repository
2. Install the required packages
3. Open the notebook and run all cells in order

The notebook will automatically download the latest AAPL data, preprocess it, train both models, and print evaluation metrics for each.

## Results

Both models were trained for 50 epochs with a hidden size of 50 units and a batch size of 32.

| Model | RMSE  | MAE   | MAPE  |
|-------|-------|-------|-------|
| RNN   | 6.54  | 5.23  | 2.21% |
| LSTM  | 9.79  | 7.75  | 3.26% |

In this particular run, the Vanilla RNN achieved lower error metrics. This is not uncommon in short-term univariate forecasting tasks where the added complexity of the LSTM may require more tuning or data to show a clear advantage.

## Model Architecture

**VanillaRNN**
- 1 RNN layer (hidden size: 50)
- 1 fully connected output layer

**LSTM**
- 1 or more stacked LSTM layers (hidden size: 50)
- Dropout regularization between layers
- 1 fully connected output layer

## Notes

- The lookback window is set to 63 trading days, roughly equivalent to one financial quarter
- Gradient clipping (max norm = 1.0) is applied during training to prevent exploding gradients
- Data is split chronologically to avoid lookahead bias