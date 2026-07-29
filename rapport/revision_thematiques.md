# Fiche de révision — thématiques du cours & questions du jury

> Objectif : être capable de répondre à n'importe quelle question sur le projet
> ET sur les notions vues en cours. Format : notion → l'essentiel → ce que tu peux dire.

---

## PARTIE 1 — Les notions du cours

### NumPy
- Tableau n-dimensionnel. `.shape` (dimensions), `.size` (nb éléments), `.dtype` (type).
- `reshape`, `flatten`, `astype`. `mean/std/sum(axis=...)` : axis=0 = colonnes, axis=1 = lignes.
- `argmin/argmax` = indice du min/max. `np.unique(..., return_counts=True)` = valeurs + occurrences.

### Pandas (préparation des données)
- `read_csv`, `head`, `info`, `describe`, `shape`, `value_counts`, `isnull().sum()`.
- Pipeline de nettoyage : doublons (`drop_duplicates`) → NaN (numérique=médiane, catégoriel=mode, ou drop si >50 % manquant) → encodage (map si binaire, `get_dummies` si multi-catégories) → séparer X/y → drop colonnes inutiles → `astype("float32")`.
- `drop_first=True` dans get_dummies : évite la colinéarité (redondance).

### Matplotlib
- `plot`, `scatter`, `bar`, `hist`, `imshow(cmap="gray")`, `subplot`/`subplots`, `title/xlabel/ylabel/legend`.

### Réseau de neurones (TensorFlow/Keras)
- API `Sequential` : on empile les couches. `Input` (forme d'entrée), `Flatten` (2D→1D), `Dense` (entièrement connectée).
- **Choix sortie/activation/loss selon le problème** (À CONNAÎTRE PAR CŒUR) :
  | Problème | Neurones sortie | Activation | Loss |
  |---|---|---|---|
  | Régression | 1 | aucune | MeanSquaredError |
  | Classif binaire | 1 | sigmoid | BinaryCrossentropy |
  | Classif multi-classes | N | softmax | SparseCategoricalCrossentropy |
- Couches cachées : activation **ReLU** (renvoie 0 si négatif, x sinon → gère la non-linéarité).
- Optimiseur : **Adam** (ajuste le learning rate automatiquement, bon choix par défaut).
- Métriques : accuracy (classif), MAE (régression).
- `compile` (loss + optimizer + metrics) → `fit` (entraînement) → `evaluate` (test) → `predict` (inférence).
- `epoch` = un passage complet sur tout le jeu d'entraînement.

### Dimensionner un réseau
- 0 couche cachée = modèle linéaire ; 1 couche = ~90 % des cas simples ; 2 = standard ; 3+ = deep.
- Règle de l'entonnoir : réduire le nb de neurones vers la sortie (784→128→64→10). Puissances de 2 (32/64/128...).

### CNN (réseaux convolutifs) — cœur de mon projet
- **Convolution** : un filtre (kernel, ex. 3x3) glisse sur l'image et produit une "carte de caractéristiques".
- Premières couches = motifs simples (bords) ; couches profondes = objets complexes.
- Image couleur = 3 canaux (RVB) → le filtre devient un volume 3x3x3.
- **MaxPooling** : garde le max sur une fenêtre 2x2 → réduit la taille de moitié, rend robuste aux petits décalages.
- Évolution des dimensions : l'image rétrécit en hauteur/largeur mais gagne en profondeur (nb de filtres). On double les filtres après chaque pooling (32→64→128).
- `Flatten` à la fin → couches Dense pour classifier.

### Transfer Learning & Fine-Tuning (LE sujet de mon projet)
- **Transfer Learning** : réutiliser un modèle pré-entraîné (MobileNetV2 sur ImageNet). On gèle ses couches (`trainable=False`) et on ne réentraîne qu'une nouvelle tête → feature extraction.
- **Fine-Tuning** : dans un 2e temps, on dégèle les dernières couches profondes et on réentraîne avec un LR très faible (1e-5) pour ajuster finement sans détruire le savoir pré-appris.
- On garde les BatchNorm gelées pendant le fine-tuning (leurs statistiques ne doivent pas être perturbées par un petit dataset).

### Overfitting / Underfitting
- **Underfitting** : modèle trop simple, mauvais même en entraînement. Remèdes : plus de couches/neurones/epochs.
- **Overfitting** : bon en entraînement, mauvais en validation (il apprend "par cœur"). Signe : la loss de validation remonte alors que celle d'entraînement descend.
- Remèdes overfitting : **Data Augmentation**, **Dropout**, **Early Stopping**, plus de données.

### Suivi de l'entraînement
- **Jeu de validation** : séparé de l'entraînement, pour surveiller la généralisation.
- **TensorBoard** : visualise les courbes train vs val (loss/accuracy). Callback `TensorBoard(log_dir=...)`.
- **Early Stopping** : `monitor='val_loss'`, `patience`, `restore_best_weights=True`.
- **Dropout** : `layers.Dropout(0.2)` désactive 20 % des neurones aléatoirement → évite la dépendance à quelques neurones.
- **Matrice de confusion** : croise réel vs prédit ; diagonale = bon ; hors-diagonale = erreurs (faux positifs / faux négatifs).

### scikit-learn
- `train_test_split(X, y, test_size=0.2, random_state=42)` : découpe train/test reproductible.
- `StandardScaler` : centre-réduit (moyenne 0, écart-type 1). `fit_transform` sur le TRAIN, `transform` seul sur le TEST → évite la fuite de données.
- `confusion_matrix` + `ConfusionMatrixDisplay`.

### Sauvegarde
- Modèle complet : `model.save('modele.keras')` puis `load_model(...)` (architecture + poids + optimiseur).
- Poids seuls : `save_weights` / `load_weights` (nécessite de recréer l'archi).

---

## PARTIE 2 — Questions probables du jury (et tes réponses)

**Q : Pourquoi MobileNetV2 plutôt que ResNet ou VGG16 ?**
R : Il est beaucoup plus léger (~3,5 M paramètres). Sans GPU et pour une démo temps réel fluide, c'est le meilleur compromis performance/vitesse. VGG16 est bien plus lourd et lent.

**Q : C'est quoi le transfer learning, en une phrase ?**
R : Réutiliser un modèle déjà entraîné sur des millions d'images pour profiter de son savoir, et l'adapter à mes objets avec très peu de données.

**Q : Différence entre transfer learning et fine-tuning ?**
R : Le transfer learning gèle le modèle de base et n'entraîne qu'une nouvelle tête. Le fine-tuning va plus loin : on dégèle les dernières couches profondes et on les réentraîne avec un LR très faible pour les spécialiser à mes objets.

**Q : Pourquoi un learning rate très faible en fine-tuning ?**
R : Pour ajuster finement les filtres pré-entraînés sans détruire le savoir accumulé. Un LR élevé effacerait ce que le modèle a appris sur ImageNet.

**Q : Comment sais-tu que tu n'as pas d'overfitting ?**
R : Je compare les courbes train et validation sur TensorBoard : elles restent proches. Si la loss de validation remontait pendant que celle d'entraînement descend, ce serait de l'overfitting.

**Q : Ton accuracy de 99 %, elle est fiable ?**
R : Non, et je l'assume : elle est optimiste à cause d'une fuite de données. Mes images viennent d'une capture continue, donc des frames quasi identiques se retrouvent en train et en validation. Le vrai juge, c'est le test en conditions réelles à la webcam.

**Q : C'est quoi une fuite de données (data leakage) ?**
R : Quand de l'information du jeu de test "fuite" dans l'entraînement. Ici, des images quasi jumelles des deux côtés du split. Résultat : le score de validation surestime la vraie performance.

**Q : Pourquoi une classe "fond" ?**
R : Pour éviter les faux positifs : sans elle, le modèle attribuerait toujours une des 3 classes, même quand il n'y a aucun objet.

**Q : Pourquoi ça marche moins bien dans un nouvel environnement ?**
R : C'est le domain shift : le modèle a été entraîné chez moi, avec certains fonds et lumières. Un environnement nouveau (l'école) le déstabilise. Je l'ai atténué avec de la data augmentation (luminosité/contraste) et en variant les fonds à la collecte.

**Q : Data augmentation, ça sert à quoi exactement ?**
R : À montrer au modèle des variantes des mêmes images (retournées, tournées, plus/moins lumineuses) à chaque epoch. Il ne voit jamais deux fois exactement la même image → il généralise mieux et surapprend moins.

**Q : Différence classification / détection ?**
R : La classification répond "quelle classe ?" en regardant toute l'image. La détection (type YOLO) localise en plus l'objet avec un cadre. Mon projet fait de la classification.

**Q : Pourquoi softmax en sortie ?**
R : Parce que c'est de la classification multi-classes. Softmax transforme les scores en probabilités qui somment à 1, une par classe.

**Q : Pourquoi geler les BatchNorm en fine-tuning ?**
R : Leurs statistiques (moyenne/variance) ont été calculées sur ImageNet. Les recalculer sur mon petit dataset les rendrait instables et dégraderait le modèle.

**Q : Si tu avais plus de temps / de données ?**
R : Un découpage propre par vidéo pour des métriques honnêtes, beaucoup plus de données dans des environnements variés, et éventuellement de la détection pour localiser l'objet.

**Q : Pourquoi normaliser/rescaler les images ?**
R : MobileNetV2 attend des pixels entre -1 et 1. Je fais ce rescaling dans le modèle. Plus généralement, normaliser aide l'optimisation à converger.

**Q : C'est quoi le class_weight, et pourquoi l'avoir utilisé ?**
R : Mon dataset était déséquilibré (fond ~547 images, montre ~334). Sans rien faire, le modèle favorise la classe majoritaire. Le class_weight donne un poids plus fort aux classes minoritaires dans la loss, pour qu'elles restent bien apprises. Grâce à ça, ma montre est reconnue à 63/64 en validation.

**Q : Pourquoi les AirPods sont plus durs à reconnaître ?**
R : C'est un petit objet. À distance de la webcam, il occupe peu de pixels et le décor (proche de ma classe "fond") domine l'image. Solution : les tenir près de la caméra pour qu'ils remplissent le cadre. C'est une limite typique de la classification d'images sur petits objets.

**Q : Tu as deux scripts de démo, pourquoi ?**
R : `04_demo_temps_reel.py` affiche les probabilités de chaque classe — utile pour déboguer pendant mes tests. `05_demo_finale.py` est épuré pour la soutenance : il affiche seulement le nom de l'objet reconnu, et rien quand il n'y a que du fond.
