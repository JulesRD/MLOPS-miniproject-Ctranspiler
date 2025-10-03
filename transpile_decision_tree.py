import joblib
import numpy as np
from sklearn.tree import export_text

def transpile_decision_tree(input_joblib_path, output_c_path):
    # Charger le modèle depuis le fichier joblib
    model = joblib.load(input_joblib_path)

    # Extraire les informations de l'arbre
    tree = model.tree_
    feature_names = ['size', 'nb_rooms', 'garden']  # Noms des caractéristiques

    # Générer le code C
    c_code = f"""
#include <stdio.h>

// Structure d'un nœud de l'arbre de décision
typedef struct {{
    int feature_index;
    float threshold;
    int left_child;
    int right_child;
    int is_leaf;
    int class_label;
}} DecisionNode;

// Fonction de prédiction pour l'arbre de décision
int predict(DecisionNode* tree, float* features) {{
    int current_node = 0;

    while (1) {{
        DecisionNode node = tree[current_node];

        if (node.is_leaf) {{
            return node.class_label;
        }}

        if (features[node.feature_index] <= node.threshold) {{
            current_node = node.left_child;
        }} else {{
            current_node = node.right_child;
        }}
    }}
}}

int main() {{
    // Définition de l'arbre de décision
    DecisionNode tree[] = {{
"""

    # Ajouter les nœuds de l'arbre au code C
    for i in range(tree.node_count):
        node = tree
        is_leaf = tree.children_left[i] == tree.children_right[i]
        if is_leaf:
            class_label = int(np.argmax(tree.value[i][0]))
            c_code += f"        {{ .is_leaf = 1, .class_label = {class_label} }},\n"
        else:
            feature_index = tree.feature[i]
            threshold = tree.threshold[i]
            left_child = int(tree.children_left[i])
            right_child = int(tree.children_right[i])
            c_code += f"        {{ .feature_index = {feature_index}, .threshold = {threshold}, .left_child = {left_child}, .right_child = {right_child}, .is_leaf = 0 }},\n"

    c_code += f"""
    }};

    // Exemple de données
    float features[] = {{1500.0f, 3.0f, 1.0f}}; // Exemple : taille, nombre de pièces, présence d'un jardin

    // Appel de la fonction de prédiction
    int predicted_class = predict(tree, features);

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
    print(f"Pour compiler le fichier C, utilisez la commande : gcc {output_c_path} -o decision_tree_program")

if __name__ == "__main__":
    transpile_decision_tree("decision_tree.joblib", "decision_tree_model.c")