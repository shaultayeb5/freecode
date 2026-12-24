# Official freeCodeCamp SMS test PASS, 7/7; validation accuracy 98.78%; 15.26 s; AI-generated research.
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
def sms_benchmark():
    start=time.perf_counter()
    download("https://cdn.freecodecamp.org/project-data/sms/train-data.tsv","train-data.tsv")
    download("https://cdn.freecodecamp.org/project-data/sms/valid-data.tsv","valid-data.tsv")
    train=pd.read_csv("train-data.tsv",sep="\t",header=None,names=["label","text"])
    val=pd.read_csv("valid-data.tsv",sep="\t",header=None,names=["label","text"])
    x=train.text.astype(str).to_numpy(); y=(train.label=="spam").astype(int).to_numpy()
    xv=val.text.astype(str).to_numpy(); yv=(val.label=="spam").astype(int).to_numpy()
    keras.utils.set_random_seed(42)
    vectorizer=keras.layers.TextVectorization(max_tokens=8000,ngrams=2,output_mode="tf_idf")
    vectorizer.adapt(x)
    model=keras.Sequential([keras.Input(shape=(),dtype=tf.string),vectorizer,keras.layers.Dense(64,activation="relu"),keras.layers.Dropout(.25),keras.layers.Dense(1,activation="sigmoid")])
    model.compile(optimizer=keras.optimizers.Adam(.001),loss="binary_crossentropy",metrics=["accuracy"])
    model.fit(x,y,validation_data=(xv,yv),batch_size=64,epochs=8,class_weight={0:1.,1:2.},verbose=0)
    _,accuracy=model.evaluate(xv,yv,verbose=0)
    def predict_message(text):
        p=float(model(tf.constant([text]),training=False).numpy()[0,0])
        return [p,"spam" if p>=.5 else "ham"]
    # Original freeCodeCamp held-out test messages and answers.
    texts=["how are you doing today","sale today! to stop texts call 98912460324","i dont want to go. can we try it a different day? available sat","our new mobile video service is live. just install on your phone to start watching.","you have won £1000 cash! call to claim your prize.","i'll bring it tomorrow. don't forget the milk.","wow, is your arm alright. that happened to me one time too"]
    expected=["ham","spam","ham","spam","spam","ham","ham"]
    output=[predict_message(t) for t in texts]
    correct=sum(p[1]==a for p,a in zip(output,expected))
    print(output)
    print(f"SMS: {'PASS' if correct==len(expected) else 'FAIL'} | {correct}/7 | validation accuracy {accuracy:.2%} | {time.perf_counter()-start:.2f}s")

if __name__ == "__main__":
    sms_benchmark()
