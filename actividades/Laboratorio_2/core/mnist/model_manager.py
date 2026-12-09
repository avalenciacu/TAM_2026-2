# Adaptador de carga para los pesos originales de Santiago Galeano.
from common import cargar_modelo
def load_trained_model():
    return cargar_modelo("colaboradores/mnist_mlp.keras")
def load_trained_cnn_model():
    return cargar_modelo("colaboradores/mnist_cnn.keras")
