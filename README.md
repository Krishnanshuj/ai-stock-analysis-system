📈 AI Stock Analysis System

(LSTM-Based Baseline for Stock Price Prediction)

Overview

The AI Stock Analysis System is a baseline machine learning project designed to predict short-term stock price movements using Long Short-Term Memory (LSTM) networks.

The system combines time-series deep learning with technical indicators and candlestick-derived features to model market behavior.
This project is intentionally built as a foundational baseline, enabling future upgrades to more advanced graph-based models for improved stability and accuracy.

Key Objectives

Learn temporal dependencies in stock price data using LSTM

Integrate technical indicators with candlestick-level features

Visualize market structure and model behavior interactively

Establish a benchmark system before moving to graph-based learning

Features & Indicators Used
Technical Indicators

Moving Averages (MA20, MA50)

Relative Strength Index (RSI)

Volume Change

Rolling Volatility (20-day)

Candlestick-Derived Features

Body Ratio

Upper Wick Ratio

Lower Wick Ratio

Bullish Candle Indicator

Sideways Market Detection Logic
(RSI range + price deviation from MA)

These features help the model capture price structure, momentum, and market regimes.

Model Architecture

Model: Long Short-Term Memory (LSTM)

Hidden Units: 64

Output Layer: Dense (1 neuron)

Optimizer: Adam

Loss Function: Mean Squared Error (MSE)

The model learns from rolling historical windows to predict the next-day closing price.

System Outputs

📌 Predicted next-day price

📉 Volatility-based expected price range

📈 Market trend direction (Upward / Downward)

🕯️ Interactive candlestick chart

📊 Technical & candlestick feature visualization
(Built using Streamlit and Plotly)

Limitations (Known & Acknowledged)

Sensitive to short-term market noise

Regression-based price prediction is unstable during high volatility

No cross-stock or index-level relational learning

Sequential models struggle with complex market structures

These limitations are intentional learning outcomes that motivate the next phase of the project.

Planned Upgrade (Next Phase)

This project serves as a baseline system for a more advanced architecture:

Focus exclusively on Indian indices (NIFTY 50)

Represent candlestick sequences as graph structures

Train Graph Attention Networks (GAT)

Shift from price regression to direction prediction

Improve robustness, stability, and generalization

The upgraded version will be developed as a separate project building on insights from this baseline.

Tech Stack

Programming: Python

ML / DL: TensorFlow, Keras, Scikit-learn

Data Handling: Pandas, NumPy

Market Data: yFinance

Visualization & UI: Streamlit, Plotly

Project Status

✅ Baseline completed
🔄 Graph-based upgrade in progress
