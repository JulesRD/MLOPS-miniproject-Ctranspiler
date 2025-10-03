import joblib
import numpy as np

def transpile_logistic_model(input_joblib_path, output_c_path):
    # Charger le modèle depuis le fichier joblib
    model = joblib.load(input_joblib_path)

    # Récupérer les coefficients et les intercepts
    coefficients = model.coef_  # Coefficients pour chaque classe
    intercepts = model.intercept_  # Intercepts pour chaque classe

    # Générer le code C
    c_code = f"""
#include <stdio.h>
#include <math.h>

// Fonction sigmoïde
float sigmoid(float x) {{
    return 1.0f / (1.0f + expf(-x));
}}

// Fonction de prédiction pour la régression logistique
int prediction(float *features, int n_features) {{
    float max_score = -INFINITY;
    int predicted_class = 0;

    // Calcul des scores pour chaque classe
    {chr(10).join([f"    float score_{i} = {intercepts[i]};" +
                   ''.join([f" score_{i} += {coeff} * features[{j}];"
                            for j, coeff in enumerate(coefficients[i])]) +
                   f" score_{i} = sigmoid(score_{i});" +
                   f" if (score_{i} > max_score) {{ max_score = score_{i}; predicted_class = {i + 1}; }}"
                   for i in range(len(intercepts))])}

    return predicted_class;
}}

// Fonction principale pour tester la prédiction
int main() {{
    // Exemple de données
    float features[] = {{4500.0f, 10.0f, 1.0f}}; // Exemple : taille, nombre de pièces, présence d'un jardin
    int n_features = {len(coefficients[0])};

    // Appel de la fonction de prédiction
    int predicted_class = prediction(features, n_features);

    // Affichage du résultat
    printf("Classe prédite : %d\\n", predicted_class);

    return 0;
}}
"""

    # Sauvegarder le code C dans un fichier
    with open(output_c_path, 'w') as f:
        f.write(c_code)

    print(f"Code C généré et sauvegardé dans {output_c_path}")

    # Afficher la commande de compilation
    print(f"Pour compiler le fichier C, utilisez la commande : gcc {output_c_path} -o logistic_prediction_program -lm")

if __name__ == "__main__":
    transpile_logistic_model("logistic_regression.joblib", "logistic_regression_model.c")