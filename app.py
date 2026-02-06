import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from data_loader import load_stock_data
from lstm_preprocessing import add_technical_features, prepare_lstm_data
from lstm_model import train_lstm_model, predict_next_price
from llm_explainer import generate_explanation


st.set_page_config(page_title="AI Stock Analysis", layout="centered")
st.title("📈 LSTM Stock Prediction (Baseline Model)")
st.caption(
    "Baseline time-series model using technical indicators and candlestick features. "
    "Future upgrade: Graph Attention Networks on index-level data."
)

stock = st.text_input("Enter Stock Symbol (AAPL, TSLA, TCS.NS)")


def prepare_plot_data(df):
    if 'Date' not in df.columns:
        df = df.reset_index()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df


def plot_candlestick(df):
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df['Date'],
                open=df['Open'],
                high=df['High'],
                low=df['Low'],
                close=df['Close'],
                increasing_line_color='green',
                decreasing_line_color='red'
            )
        ]
    )

    fig.update_layout(
        title="🕯️ Candlestick Chart (Market Structure)",
        xaxis_title="Date",
        yaxis_title="Price",
        height=500,
        template="plotly_dark"
    )
    return fig


if st.button("Analyze"):

    df = load_stock_data(stock)

    if df is None or df.empty:
        st.error("❌ Invalid stock symbol or no data found.")
        st.stop()

    if len(df) < 150:
        st.error("❌ Not enough historical data.")
        st.stop()

    df = add_technical_features(df)

    if len(df) < 100:
        st.error("❌ Insufficient data after indicators.")
        st.stop()

    
    X, y, scaler = prepare_lstm_data(df)
    model = train_lstm_model(X, y)

    last_seq = X[-1]
    predicted_price = predict_next_price(model, last_seq, scaler)

  
    latest_price = float(df['Close'].iloc[-1])
    past_price = float(df['Close'].iloc[-10])
    trend = "Upward 📈" if latest_price > past_price else "Downward 📉"

  
    volatility = df['Volatility'].iloc[-1]
    lower = predicted_price * (1 - volatility)
    upper = predicted_price * (1 + volatility)

  
    plot_df = prepare_plot_data(df)

    st.subheader("📊 Historical Close Price")
    st.line_chart(plot_df.set_index('Date')['Close'])

    st.subheader("🕯️ Candlestick Chart")
    st.plotly_chart(plot_candlestick(plot_df), use_container_width=True)

  
    st.subheader("🧠 Candlestick Influence ")
    influence_df = df[['Body_Ratio', 'Upper_Wick_Ratio', 'Lower_Wick_Ratio']]
    st.line_chart(influence_df)

   
    st.success(f"Predicted Next-Day Price: ₹{predicted_price:.2f}")
    st.info(f"Expected Range: ₹{lower:.2f} – ₹{upper:.2f}")
    st.info(generate_explanation(stock, predicted_price, trend))
