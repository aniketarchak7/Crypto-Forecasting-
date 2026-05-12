from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
import pandas as pd
import plotly.graph_objects as go


def arima_forecast(df):

    if df.empty or len(df) < 30:
        return pd.DataFrame({
            "Forecast": ["Not enough data for ARIMA"]
        })

    try:
        close_data = df['Close'].dropna()

        model = ARIMA(close_data, order=(1, 1, 1))

        model_fit = model.fit()

        forecast = model_fit.forecast(steps=30)

        forecast_df = pd.DataFrame({
            "Forecast": forecast
        })

        return forecast_df

    except Exception as e:
        return pd.DataFrame({
            "Forecast Error": [str(e)]
        })


def prophet_forecast(df):

    if df.empty:
        return go.Figure()

    try:
        prophet_df = df[['Date', 'Close']].copy()

        prophet_df.columns = ['ds', 'y']

        prophet_df.dropna(inplace=True)

        model = Prophet()

        model.fit(prophet_df)

        future = model.make_future_dataframe(periods=30)

        forecast = model.predict(future)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yhat'],
            mode='lines',
            name='Forecast'
        ))

        fig.update_layout(
            title="Prophet Forecast",
            xaxis_title="Date",
            yaxis_title="Price"
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=str(e))
        return fig