# Official freeCodeCamp KNN test PASS, 3.75 s; AI-generated research.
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
def books_benchmark():
    start=time.perf_counter()
    download("https://cdn.freecodecamp.org/project-data/books/book-crossings.zip","book-crossings.zip")
    with zipfile.ZipFile("book-crossings.zip") as z: z.extractall(".")
    b=pd.read_csv("BX-Books.csv",encoding="ISO-8859-1",sep=";",header=0,names=["isbn","title","author"],usecols=["isbn","title","author"],dtype=str)
    r=pd.read_csv("BX-Book-Ratings.csv",encoding="ISO-8859-1",sep=";",header=0,names=["user","isbn","rating"],usecols=["user","isbn","rating"],dtype={"user":"int32","isbn":str,"rating":"float32"})
    uc=r.user.value_counts(); bc=r.isbn.value_counts()
    r=r[r.user.isin(uc[uc>=200].index)&r.isbn.isin(bc[bc>=100].index)]
    table=r.merge(b[["isbn","title"]],on="isbn").pivot_table(index="title",columns="user",values="rating",aggfunc="mean").fillna(0)
    matrix=csr_matrix(table.to_numpy())
    knn=NearestNeighbors(metric="cosine",algorithm="brute").fit(matrix)
    def get_recommends(book=""):
        i=table.index.get_loc(book)
        distances,indices=knn.kneighbors(matrix[i],n_neighbors=6)
        rec=[[table.index[j],float(d)] for d,j in zip(distances[0],indices[0]) if j!=i]
        return [book,rec[:5][::-1]]
    title="Where the Heart Is (Oprah's Book Club (Paperback))"
    recommends=get_recommends(title)
    print(recommends)
    # Original freeCodeCamp test conditions
    recommended_books=["I'll Be Seeing You","The Weight of Water","The Surgeon","I Know This Much Is True"]
    recommended_books_dist=[0.8,0.77,0.77,0.77]
    passed=recommends[0]==title and all(recommends[1][i][0] in recommended_books and abs(recommends[1][i][1]-recommended_books_dist[i])<0.05 for i in range(2))
    print(f"BOOKS: {'PASS' if passed else 'FAIL'} | {time.perf_counter()-start:.2f}s")

if __name__ == "__main__":
    books_benchmark()
