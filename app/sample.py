import numpy as np
import pandas as pd

def generate_data(n=100):
    return pd.DataFrame({
        "age": np.random.randint(30, 80, n),
        "chol": np.random.randint(150, 300, n),
        "trestbps": np.random.randint(90, 180, n),
        "thalach": np.random.randint(100, 200, n)
    })
df = generate_data(100)
print(df)
