import pandas as pd


def load_data(path="data/proctoring_data.csv"):
    """
    Load the dataset from CSV.
    """
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    """
    Split dataset into features and target.
    """
    X = df.drop("Cheating", axis=1)
    y = df["Cheating"]
    return X, y


if __name__ == "__main__":
    df = load_data()
    X, y = preprocess_data(df)

    print("Dataset Loaded Successfully!")
    print(df.head())
    print("\nFeatures:")
    print(X.columns.tolist())