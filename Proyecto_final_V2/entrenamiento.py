import urllib.request, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

tf.keras.utils.set_random_seed(42)
root = Path("HASYv2")
root.mkdir(exist_ok=True)
if not list(root.rglob("hasy-data-labels.csv")):
    urllib.request.urlretrieve("https://zenodo.org/records/259444/files/HASYv2.tar.bz2", "HASYv2.tar.bz2")
    with tarfile.open("HASYv2.tar.bz2") as t:
        t.extractall(root, filter="data")
ruta = next(root.rglob("hasy-data-labels.csv"))
df = pd.read_csv(ruta)
nombres = ["Fuego", "Agua", "Tierra", "Aire", "Otros"]
familias = [
    [r"\Delta", r"\triangle", r"\vartriangle", r"\triangledown", r"\nabla", r"\triangleleft", r"\triangleright"],
    [r"\sim", r"\backsim", "S", "s", r"\mathcal{S}", r"\mathfrak{S}"],
    [r"\circ", "O", "o", "0", r"\fullmoon", r"\degree"],
    [r"\times", "X", "x", r"\mathcal{X}", r"\mathfrak{X}"]
]
simbolos = {s:i for i, grupo in enumerate(familias) for s in grupo}
for s,i in simbolos.items():
    print(nombres[i], s, int((df.latex == s).sum()))
df["clase"] = df.latex.map(simbolos).fillna(4).astype(int)
# Mantener ejemplos de cada etiqueta positiva, sin duplicarlos.
positivos = df[df.clase != 4]
positivos = pd.concat([g.sample(min(len(g), 600), random_state=42) for _,g in positivos.groupby("latex")])
otros = df[df.clase == 4]
negativos = [r"\diamond", r"\lozenge", r"\diamondsuit", r"\square", r"\lightning", r"\wedge", r"\vee", r"\approx", "+", "8", "6", "9", "Z", "z"]
partes = [g.sample(min(len(g), 150), random_state=42) for _,g in otros[otros.latex.isin(negativos)].groupby("latex")]
dificiles = pd.concat(partes) if partes else otros.iloc[:0]
restantes = otros.drop(index=dificiles.index)
aleatorios = pd.concat([g.sample(min(len(g), 12), random_state=42) for _,g in restantes.groupby("latex")])
df = pd.concat([positivos, dificiles, aleatorios], ignore_index=True)
print(df.groupby("clase").size())
assert set(df.clase) == set(range(5)), "Falta una familia"
def preparar(imagen):
    imagen = ImageOps.invert(imagen.convert("L"))
    bbox = imagen.point(lambda x: 255 if x > 32 else 0).getbbox()
    salida = Image.new("L", (32, 32))
    if bbox:
        im = ImageOps.contain(imagen.crop(bbox), (26, 26))
        salida.paste(im, ((32-im.width)//2, (32-im.height)//2))
    return np.asarray(salida, dtype="float32").reshape(1024)/255

def leer(p):
    with Image.open(ruta.parent / p) as im:
        return preparar(im)

X = np.stack([leer(p) for p in df.path])
y = df.clase.to_numpy()
fig, axs = plt.subplots(5, 8, figsize=(12, 7))
rng = np.random.default_rng(42)
for i in range(5):
    ids = rng.choice(np.where(y==i)[0], 8, replace=False)
    for j,k in enumerate(ids):
        axs[i,j].imshow(X[k].reshape(32,32), cmap="gray")
        axs[i,j].axis("off")
    axs[i,0].set_title(nombres[i])
plt.tight_layout()
plt.show()
x_train, x_tmp, y_train, y_tmp = train_test_split(X,y,test_size=.30,stratify=y,random_state=42)
x_val,x_test,y_val,y_test = train_test_split(x_tmp,y_tmp,test_size=.5,stratify=y_tmp,random_state=42)
# Pesos calculados exclusivamente con entrenamiento.
counts = np.bincount(y_train, minlength=5)
pesos = {i:len(y_train)/(5*int(n)) for i,n in enumerate(counts)}
In = tf.keras.layers.Input(shape=(1024,))
Cp1 = tf.keras.layers.Dense(64, activation="relu")(In)
Cp2 = tf.keras.layers.Dense(64, activation="relu")(Cp1)
Out = tf.keras.layers.Dense(5, activation="softmax")(Cp2)
Model = tf.keras.Model(inputs=In, outputs=Out)
Model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
Model.fit(x_train,y_train,epochs=30,batch_size=32,validation_data=(x_val,y_val),class_weight=pesos)
P = Model.predict(x_val,verbose=0)
pred = P.argmax(axis=1)
margen = np.sort(P,axis=1)[:,-1]-np.sort(P,axis=1)[:,-2]
filas = []
for u in [.50,.60,.70,.80,.85,.90,.95,.99]:
    a = (pred!=4)&(P.max(axis=1)>=u)&(margen>=.20)
    filas.append([u, np.mean((a & (pred==y_val))[y_val!=4]), np.mean(a[y_val==4]), np.mean((a & (pred!=y_val))[y_val!=4])])
print(pd.DataFrame(filas,columns=["Umbral","Aceptacion correcta","Falsos positivos Otros","Poder equivocado"]).to_string(index=False))
Model.evaluate(x_test,y_test)
yp = Model.predict(x_test,verbose=0).argmax(axis=1)
print(classification_report(y_test,yp,labels=range(5),target_names=nombres,zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test,yp,labels=range(5),display_labels=nombres)
plt.show()
Model.save("modelo_simbolos.keras")
from google.colab import files
files.download("modelo_simbolos.keras")
