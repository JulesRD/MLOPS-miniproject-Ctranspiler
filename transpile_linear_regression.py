import joblib
import numpy as np

def generate_sigmoid_function():
    # Code C pour la fonction sigmoïde
    sigmoid_code = """
// Fonction sigmoïde
float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}
"""
    return sigmoid_code

def transpile_model(input_joblib_path, output_c_path, model_type="linear"):
    # Charger le modèle depuis le fichier joblib
    model = joblib.load(input_joblib_path)

    # Récupérer les coefficients et le biais
    coefficients = model.coef_
    intercept = model.intercept_
    if model_type == "logistic":
        coefficients = model.coef_[0]  # Pour la régression logistique, coef_ est un tableau 2D
        intercept = model.intercept_[0]

    # Générer le code C pour la fonction sigmoïde si c'est une régression logistique
    sigmoid_code = generate_sigmoid_function() if model_type == "logistic" else ""

    # Générer le code C pour la fonction de prédiction
    prediction_code = f"""
#include <stdio.h>
#include <math.h>

{sigmoid_code}

// Fonction de prédiction
float prediction(float *features, int n_features) {{
    float z = {intercept}; // Initialisation avec le biais

    // Ajout des termes de la combinaison linéaire
    {chr(10).join([f"    z += {coeff} * features[{i}];" for i, coeff in enumerate(coefficients)])}

    {"return sigmoid(z);" if model_type == "logistic" else "return z;"}
}}

// Fonction principale pour tester la prédiction
int main() {{
    // Exemple de données
    float features[] = {{1500.0f, 3.0f, 1.0f}}; // Exemple : taille, nombre de pièces, présence d'un jardin
    int n_features = {len(coefficients)};

    // Appel de la fonction de prédiction
    float predicted_value = prediction(features, n_features);

    // Affichage du résultat
    printf("Valeur prédite : %.4f\\n", predicted_value);

    return 0;
}}
"""

    # Sauvegarder le code C dans un fichier
    with open(output_c_path, 'w') as f:
        f.write(prediction_code)

    print(f"Code C généré et sauvegardé dans {output_c_path}")

    # Afficher la commande de compilation
    print(f"Pour compiler le fichier C, utilisez la commande : gcc {output_c_path} -o {output_c_path[:-2]} -lm")

if __name__ == "__main__":
    # Exemple d'utilisation pour une régression logistique
    transpile_model("logistic_regression.joblib", "logistic_regression_model.c", model_type="logistic")