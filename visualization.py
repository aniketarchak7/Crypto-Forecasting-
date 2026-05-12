import matplotlib.pyplot as plt


def plot_data(df):
    plt.figure(figsize=(12, 6))
    plt.plot(df['Close'])
    plt.title("Crypto Price Trend")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.show()