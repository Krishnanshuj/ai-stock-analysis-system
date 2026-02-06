import yfinance as yf

def load_stock_data(symbol, period="5y"):
    df = yf.download(symbol, period=period, progress=False)

    if df is None or df.empty:
        return None

    df.reset_index(inplace=True)
    return df

