# Ejecutar en Google Colab: %run entrenamiento.py
import urllib.request, tarfile
from pathlib import Path
import pandas as pd
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

tf.keras.utils.set_random_seed(42)
root = Path("HASYv2")
root.mkdir(exist_ok=True)
if not list(root.rglob("hasy-data-labels.csv")):
    urllib.request.urlretrieve("https://zenodo.org/records/259444/files/HASYv2.tar.bz2", "HASYv2.tar.bz2")
    with tarfile.open("HASYv2.tar.bz2") as t:
        t.extractall(root, filter="data")
ruta = next(root.rglob("hasy-data-labels.csv"))
df = pd.read_csv(ruta)
mapa = {r"\Delta":0,r"\triangle":0,r"\vartriangle":0,
        r"\sim":1,r"\backsim":1,r"\diamond":2,
        r"\lozenge":2,r"\diamondsuit":2,r"\lightning":3}
df["clase"] = df.latex.map(mapa).fillna(4).astype(int)
print(df.groupby("clase").size())
assert set(df.clase)==set(range(5)), "Falta alguna familia: revisar etiquetas HASYv2."
df = pd.concat([g.sample(min(len(g),1000),random_state=42) for _,g in df.groupby("clase")])

def preparar(path):
    ink = ImageOps.invert(Image.open(path).convert("L"))
    bbox = ink.point(lambda x: 255 if x>32 else 0).getbbox()
    out = Image.new("L",(32,32))
    if bbox:
        im = ImageOps.contain(ink.crop(bbox),(26,26))
        out.paste(im,((32-im.width)//2,(32-im.height)//2))
    return np.asarray(out,dtype="float32").reshape(1024)/255

X = np.stack([preparar(ruta.parent / p) for p in df.path])
y = df.clase.to_numpy()
x_train,x_test,y_train,y_test = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
model = tf.keras.Sequential([tf.keras.Input((1024,)),tf.keras.layers.Dense(64,activation="relu"),tf.keras.layers.Dense(64,activation="relu"),tf.keras.layers.Dense(5,activation="softmax")])
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
model.fit(x_train,y_train,epochs=30,batch_size=32,validation_split=.2)
model.evaluate(x_test,y_test)
model.save("modelo_simbolos.keras")
from google.colab import files
files.download("modelo_simbolos.keras")
