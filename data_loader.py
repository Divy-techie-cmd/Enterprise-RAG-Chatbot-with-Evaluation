import pandas as pd
from .generate_data import PATH, generate


def load_data():
    return pd.read_csv(PATH) if PATH.exists() else generate()
