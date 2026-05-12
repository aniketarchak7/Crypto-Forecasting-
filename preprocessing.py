def preprocess_data(df):
    df = df.copy()

    df.dropna(inplace=True)

    df['Moving_Average_7'] = df['Close'].rolling(window=7).mean()
    df['Moving_Average_30'] = df['Close'].rolling(window=30).mean()

    return df
