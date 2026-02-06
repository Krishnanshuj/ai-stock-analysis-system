def generate_explanation(stock, price, trend):
    return f"""
🤖 AI Market Analysis for {stock}

The LSTM model analyzed historical price sequences and temporal trends.
Based on recent momentum, the predicted next price is ₹{round(price, 2)}.

Market Trend: {trend}
This prediction is generated using deep learning on time-series data.
"""
