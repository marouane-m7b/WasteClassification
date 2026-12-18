# Waste Classification

Projet intégrateur de Deep Learning. L'application classera une photo contenant un seul déchet dans l'une des six catégories de TrashNet : verre, papier, carton, plastique, métal ou autres déchets.

## Démarrer l'API

Depuis la racine du projet sous Windows PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app:app
```

- État de l'API : http://127.0.0.1:8000/health
- Documentation interactive : http://127.0.0.1:8000/docs

## Étapes du projet

1. Télécharger [TrashNet](https://github.com/garythung/trashnet) dans `data/` et préparer les jeux d'entraînement, de validation et de test.
2. Comparer un CNN de référence et MobileNetV2 sur le même jeu de test. Exporter le meilleur modèle dans `models/best_model.keras` et consigner les métriques dans `results/`.
3. Ajouter `GET /model-info` et `POST /predict`, puis tester les prédictions et les erreurs de validation.
4. Développer l'interface Streamlit avec aperçu, trois meilleures classes, graphique, durée, historique, export CSV et retour utilisateur.
5. Préparer le rapport, la présentation et la vidéo de démonstration.

Les données et poids du modèle sont ignorés par Git. Inclure le modèle sauvegardé dans le dossier de remise.
