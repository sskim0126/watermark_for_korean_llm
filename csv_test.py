import pandas as pd
import numpy as np

df = pd.read_csv("result/with_watermark_delta2.0_gamma0.252.csv")

print(np.mean(df["ppl"]))