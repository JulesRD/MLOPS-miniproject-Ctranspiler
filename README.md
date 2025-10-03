# Transpileurs Scikit-Learn → C

## Prérequis
- Python 3.x avec `scikit-learn`, `pandas`, `joblib`, `numpy`
- Compilateur C (`gcc`)

---

## Régression Linéaire
1. Entraîner le modèle :
   ```bash
   python build_model.py
   ```
   → Génère `regression.joblib`.

2. Transpiler :
   ```bash
   python transpile_simple_model.py
   ```
   → Génère `regression_model.c`.

3. Compiler et exécuter :
   ```bash
   gcc regression_model.c -o regression_program && ./regression_program
   ```

---

## Régression Logistique
1. Entraîner le modèle :
   ```bash
   python build_logistic_model.py
   ```
   → Génère `logistic_regression.joblib`.

2. Transpiler :
   ```bash
   python transpile_logistic_model.py
   ```
   → Génère `logistic_regression_model.c`.

3. Compiler et exécuter :
   ```bash
   gcc logistic_regression_model.c -o logistic_prediction_program -lm && ./logistic_prediction_program
   ```

---

## Arbre de Décision
1. Entraîner le modèle :
   ```bash
   python build_decision_tree.py
   ```
   → Génère `decision_tree.joblib`.

2. Transpiler :
   ```bash
   python transpile_decision_tree.py
   ```
   → Génère `decision_tree_model.c`.

3. Compiler et exécuter :
   ```bash
   gcc decision_tree_model.c -o decision_tree_program && ./decision_tree_program
   ```

---
**Note** : Assurez-vous que `houses.csv` est dans le même répertoire.