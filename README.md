# Waste Classification

Projet intégrateur de Deep Learning. L'application classera une photo contenant un seul déchet dans l'une des six catégories de TrashNet : verre, papier, carton, plastique, métal ou autres déchets.

## Démarrer l’application

Depuis la racine du projet sous Windows PowerShell. Si l’environnement existe
déjà, passez directement au lancement des deux services :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt -r interface/requirements.txt
```

Dans le premier terminal, démarrez FastAPI :

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app
```

Dans un second terminal, démarrez Streamlit :

```powershell
.\.venv\Scripts\python.exe -m streamlit run interface/main.py
```

Ouvrez l’interface sur http://localhost:8501 ou consultez Swagger sur
http://127.0.0.1:8000/docs. L’API expose `GET /health`, `GET /model-info`
et `POST /predict` (formulaire multipart avec le champ `file`).

Le serveur charge une fois `models/experiment_best_model.pth`. Si le modèle
n’est pas encore disponible, exécutez le notebook d’entraînement. La variable
`WASTE_MODEL_PATH` permet de choisir un autre checkpoint et `WASTE_API_URL`
de configurer l’adresse utilisée par Streamlit. Le modèle tourne sur CPU pour
la démonstration. L’historique et les avis restent en mémoire pendant la
session Streamlit et peuvent être exportés en CSV.

Pour tester l’API depuis l’environnement du notebook :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Étapes du projet

1. Télécharger [TrashNet](https://github.com/garythung/trashnet) dans `data/` et préparer les jeux d'entraînement, de validation et de test.
2. Comparer un CNN de référence et MobileNetV2 sur le même jeu de test. Exporter le meilleur modèle dans `models/best_model.pth` et consigner les métriques dans `results/`.
3. Servir le modèle avec FastAPI et tester les prédictions et les erreurs de validation.
4. Utiliser l'interface Streamlit avec aperçu, trois meilleures classes, graphique, durée, historique, export CSV et retour utilisateur.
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

## Première expérience — résultats de référence

TrashNet contient 2 527 fichiers image. Après déduplication et exclusion des
images aux étiquettes contradictoires, l'expérience utilise 2 521 images,
réparties en six classes. La graine 42 fixe les manifestes stratifiés :
1 765 images d'entraînement, 378 de validation et 378 de test.

Les deux modèles ont été entraînés pendant 8 époques chacun. Le CNN part de
poids aléatoires. MobileNetV2 utilise des poids ImageNet avec son extracteur de
caractéristiques gelé. Le meilleur checkpoint de chaque modèle a été choisi
selon le Macro F1 de validation.

| Modèle | Macro F1 validation | Exactitude test | Macro F1 test |
| --- | ---: | ---: | ---: |
| CNN | 51,71 % | 59,52 % | 51,38 % |
| MobileNetV2 | 82,72 % | 87,04 % | 84,23 % |

MobileNetV2 a correctement classé 329 images sur 378. Dans la classe « autres
déchets » (trash), il en a retrouvé 11 sur 21 (rappel de 52,38 %). Neuf photos de
verre ont été classées comme plastique. Le carton et le papier ont été confondus
12 fois au total. La validation permet de sélectionner la prochaine expérience.
Le test TrashNet a déjà été consulté et sert de comparaison sur le même jeu.

Les sorties de référence se trouvent dans `results/comparison.csv`,
`results/confusion_matrix.png` et `models/best_model.pth`. La copie locale
`data/entrainement_evaluation-completed.ipynb` conserve les sorties du notebook.

## Deuxième expérience — pondération et réglage fin

Relancer `notebooks/entrainement_evaluation.ipynb` avec le même noyau et les
mêmes manifestes. Le notebook compare quatre variantes sur la validation :

1. CNN de référence, 8 époques.
2. MobileNetV2 avec extracteur gelé, 8 époques.
3. MobileNetV2 gelé avec pondération inverse de la racine des effectifs de
   chaque classe du jeu d'entraînement, 8 époques.
4. Réglage fin des trois derniers blocs convolutifs et de la projection finale
   à partir du meilleur checkpoint pondéré, jusqu'à 5 époques à un taux
   d'apprentissage de 0,0001. La normalisation par lots reste gelée.

Le Macro F1 de validation sélectionne la variante. La comparaison inclut la
précision, le rappel et le F1 de la classe `trash`. Le notebook calcule ensuite
les métriques de test pour la variante sélectionnée.

Le nouveau modèle est écrit dans `models/experiment_best_model.pth`.
Les métriques de validation, le résultat de test et la matrice de confusion
sont écrits dans `results/experiments/`. Les fichiers de référence de la
première expérience restent disponibles pour le rapport.

### Résultat de la deuxième expérience

Le meilleur Macro F1 de validation est obtenu par **MobileNetV2 avec pondération
et réglage fin** (86,94 %). Le modèle retenu est
`models/experiment_best_model.pth`.

| Modèle | Macro F1 validation | Exactitude test | Macro F1 test | Rappel trash test |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV2 de référence | 82,72 % | 87,04 % | 84,23 % | 52,38 % |
| MobileNetV2 pondéré et affiné | 86,94 % | 88,36 % | 86,91 % | 80,95 % |

Le nouveau modèle reconnaît 17 des 21 images de la classe `trash`, contre 11
au premier essai. Sur ses 24 prédictions `trash`, 17 sont correctes (70,83 %
de précision). La confusion verre → plastique persiste : 10 des 75 images de
verre sont classées comme plastique, contre 9 au premier essai.

Les fichiers dans `results/experiments/` contiennent la comparaison, la matrice
de confusion et les métriques du test par classe. Le checkpoint retenu a été
rechargé et a reproduit 334 prédictions correctes sur les 378 images de test.

### Moyenne des prédictions sur deux orientations

L'API moyenne les probabilités de l'image et de son reflet horizontal sans
réentraîner le modèle. Avec le même checkpoint, cette variante passe de
88,36 % à 89,15 % d'exactitude en validation et de 88,36 % à 89,68 % sur le
jeu de test déjà utilisé. Elle reconnaît 339 images sur 378, avec un Macro F1
test de 88,62 %. Les métriques de cette méthode sont consignées séparément
dans `results/experiments/test_inference_metrics.csv`.

## Réentraînement final

Dans JupyterLab, ouvrir `notebooks/reentrainement_final.ipynb`, sélectionner
**Python (Waste Classification)** et lancer **Run → Run All Cells**. Le notebook
reprend `models/experiment_best_model.pth` et conserve les manifestes existants.

Il compare le checkpoint actuel à deux réentraînements de huit époques :
transformations géométriques légères, puis les mêmes transformations avec
variations de luminosité, de contraste et de couleurs. Les deux variantes
utilisent la perte pondérée et un taux d’apprentissage décroissant. Le Macro F1
de validation choisit le candidat en appliquant la même moyenne sur deux
orientations que l’API. Si le modèle de référence reste premier, il est retenu.

Les sorties sont écrites dans `models/final_candidate.pth` et
`results/final_retraining/`. Le modèle et les résultats actuellement utilisés
par l’API restent disponibles. Le score de référence à dépasser sur le test
TrashNet est **89,68 %** d’exactitude et **88,62 %** de Macro F1.
