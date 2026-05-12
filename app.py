import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_loader import load_crypto_data
from utils.preprocessing import preprocess_data
from utils.forecasting import arima_forecast, prophet_forecast
from utils.sentiment import analyze_sentiment

st.set_page_config(page_title="Crypto Forecast Dashboard", layout="wide")

st.title("Cryptocurrency Time Series Forecasting")

crypto = st.selectbox(
    "Select Cryptocurrency",
    ["BTC-USD", "ETH-USD", "DOGE-USD"]
)

start_date = st.date_input("Start Date", pd.to_datetime("2022-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("today"))

df = load_crypto_data(crypto, start_date, end_date)
df = preprocess_data(df)

st.subheader("Historical Price Data")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df.index,
    y=df['Close'],
    mode='lines',
    name='Closing Price'
))

st.plotly_chart(fig, use_container_width=True)

st.subheader("ARIMA Forecast")
arima_result = arima_forecast(df)
st.line_chart(arima_result)

st.subheader("Prophet Forecast")
prophet_result = prophet_forecast(df)
st.plotly_chart(prophet_result)

st.subheader("Market Sentiment Analysis")

sample_news = [
    "Bitcoin is gaining strong momentum in the market",
    "Crypto investors are worried about market volatility",
    "Ethereum adoption is increasing rapidly"
]

for news in sample_news:
    sentiment = analyze_sentiment(news)
    st.write(f"News: {news}")
    st.write(f"Sentiment Score: {sentiment}")
    st.write("---")
