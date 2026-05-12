import yfinance as yf
import pandas as pd


def load_crypto_data(symbol, start_date, end_date):
    try:
        data = yf.download(
            symbol,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True
        )

        if data.empty:
            print("No data found")
            return pd.DataFrame()

        data.reset_index(inplace=True)

        return data

    except Exception as e:
        print("Error:", e)
        return pd.DataFrame()