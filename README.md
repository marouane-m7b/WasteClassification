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
2. Comparer un CNN de référence et MobileNetV2 sur le même jeu de test. Exporter le meilleur modèle dans `models/best_model.pth` et consigner les métriques dans `results/`.
3. Ajouter `GET /model-info` et `POST /predict`, puis tester les prédictions et les erreurs de validation.
4. Développer l'interface Streamlit avec aperçu, trois meilleures classes, graphique, durée, historique, export CSV et retour utilisateur.
5. Préparer le rapport, la présentation et la vidéo de démonstration.

Les données et poids du modèle sont ignorés par Git. Inclure le modèle sauvegardé dans le dossier de remise.

## Entraînement sur Windows avec la RTX 5070

Depuis la racine du projet, dans PowerShell :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r notebooks/requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_gpu.py
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name waste-classification --display-name "Python (Waste Classification)"
.\.venv\Scripts\python.exe -m jupyterlab
```

Ouvrir `notebooks/entrainement_evaluation.ipynb` dans JupyterLab, sélectionner
le noyau **Python (Waste Classification)**, puis utiliser **Run > Run All Cells**.
Dans VS Code, ouvrir le même notebook et choisir `.venv\Scripts\python.exe`
comme noyau. Le premier entraînement MobileNetV2 télécharge les poids ImageNet.

PyTorch avec CUDA 12.8 permet d'utiliser le GPU directement sous Windows.
Le découpage stratifié, avec graine 42, contient 1 765 images d'entraînement,
378 de validation et 378 de test, après déduplication. Les trois images ayant des étiquettes contradictoires sont exclues. Les manifestes sont écrits dans `data/`.
