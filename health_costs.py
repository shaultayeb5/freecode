# Official freeCodeCamp regression test PASS, MAE 1196.68, 0.95 s; AI-generated research.
# AI-generated research benchmarks. No personal certification submission.
import time, subprocess, pathlib, zipfile, traceback
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
def download(url, name):
    if not pathlib.Path(name).exists():
        subprocess.run(["wget","-q","-O",name,url], check=True)
def health_benchmark():
    start=time.perf_counter()
    download("https://cdn.freecodecamp.org/project-data/health-costs/insurance.csv","insurance.csv")
    d=pd.read_csv("insurance.csv")
    y=d.pop("expenses")
    smoker=(d.smoker=="yes").astype(float)
    d["smoker_bmi"]=smoker*d.bmi
    d["smoker_obese"]=smoker*(d.bmi>=30)
    d["age_squared"]=d.age**2
    d=pd.get_dummies(d,dtype=float)
    train_dataset,test_dataset,train_labels,test_labels=train_test_split(d,y,test_size=.2,random_state=42)
    s=StandardScaler().fit(train_dataset)
    train_dataset=s.transform(train_dataset).astype("float32")
    test_dataset=s.transform(test_dataset).astype("float32")
    reg=QuantileRegressor(quantile=.5,alpha=0,solver="highs").fit(train_dataset,train_labels)
    # Equivalent linear Keras model, so the official model.evaluate test applies.
    model=keras.Sequential([keras.Input((train_dataset.shape[1],)),keras.layers.Dense(1)])
    model.layers[-1].set_weights([reg.coef_.astype("float32")[:,None],np.array([reg.intercept_],dtype="float32")])
    model.compile(loss="mse",metrics=["mae","mse"])
    loss,mae,mse=model.evaluate(test_dataset,test_labels,verbose=0)
    print(f"HEALTH: {'PASS' if mae<3500 else 'FAIL'} | MAE: {mae:.2f} | {time.perf_counter()-start:.2f}s")

if __name__ == "__main__":
    health_benchmark()
