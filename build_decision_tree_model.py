import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
import joblib

def build_decision_tree_model():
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

    # Entraîner le modèle d'arbre de décision
    model = DecisionTreeClassifier()
    model.fit(X, y)

    # Sauvegarder le modèle
    joblib.dump(model, "decision_tree.joblib")

build_decision_tree_model()