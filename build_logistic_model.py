import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib

def build_logistic_model():
    # Charger le dataset
    df = pd.read_csv('houses.csv')

    # Extraire les caractéristiques
    X = df[['size', 'nb_rooms', 'garden']]

    # Discrétiser la variable cible 'price' en trois classes
    conditions = [
        (df['price'] <= 50000),
        (df['price'] > 50000) & (df['price'] <= 100000),
        (df['price'] > 100000)
    ]
    choices = [1, 2, 3]
    y = np.select(conditions, choices)

    # Entraîner le modèle de régression logistique
    model = LogisticRegression(multi_class='multinomial', solver='lbfgs')
    model.fit(X, y)

    # Sauvegarder le modèle
    joblib.dump(model, "logistic_regression.joblib")

if __name__ == "__main__":
    build_logistic_model()
