"""
02 - Entrainement : Transfer Learning (baseline)
------------------------------------------------
Etape 1 du projet : on utilise MobileNetV2 pre-entraine (ImageNet) comme
EXTRACTEUR DE CARACTERISTIQUES (couches gelees), et on entraine seulement une
petite tete de classification sur nos 4 classes.

Sortie :
  - models/modele_baseline.keras   (le modele entraine)
  - models/classes.txt             (l'ordre des classes)
  - rapport/courbes_baseline.png   (accuracy/loss train vs val)
  - rapport/matrice_confusion_baseline.png
  - logs/                          (pour TensorBoard)

Commande : python 02_entrainement.py
Puis, pour visualiser :  tensorboard --logdir logs
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, losses, optimizers, callbacks
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ------------------------------------------------------------------
# Hyperparametres
# ------------------------------------------------------------------
DOSSIER_DATASET = "dataset"
IMG_SIZE = (224, 224)      # taille d'entree de MobileNetV2
BATCH_SIZE = 32
EPOCHS = 20                # Early Stopping arretera avant si besoin
SEED = 123

# ------------------------------------------------------------------
# 1. Chargement des donnees (train / validation)
# ------------------------------------------------------------------
# validation_split=0.2 -> 80 % entrainement, 20 % validation.
train_ds = tf.keras.utils.image_dataset_from_directory(
    DOSSIER_DATASET,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DOSSIER_DATASET,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes :", class_names)

# Sauvegarde de l'ordre des classes (indispensable pour la demo)
os.makedirs("models", exist_ok=True)
with open("models/classes.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(class_names))

# Pondération des classes (class_weight) pour compenser le déséquilibre du
# dataset (ex. fond_autre bien plus fourni que ma_montre). Chaque classe reçoit
# un poids inversement proportionnel à son nombre d'images : les classes
# minoritaires comptent davantage dans la loss -> elles restent bien apprises.
compte = {}
for i, nom in enumerate(class_names):
    compte[i] = len([f for f in os.listdir(os.path.join(DOSSIER_DATASET, nom))
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))])
total_images = sum(compte.values())
class_weight = {i: total_images / (num_classes * n) for i, n in compte.items()}
print("Pondération des classes :",
      {class_names[i]: round(w, 2) for i, w in class_weight.items()})

# Optimisation du pipeline (cache + prefetch pour aller plus vite)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# ------------------------------------------------------------------
# 2. Construction du modele
# ------------------------------------------------------------------
# Data augmentation : le modele voit des variantes -> moins d'overfitting ET
# meilleure robustesse au changement d'environnement (domain shift : entraine
# a la maison, utilise a l'ecole). La luminosite/contraste aleatoires aident a
# supporter un eclairage different le jour de la demo.
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomBrightness(0.2),   # +/- luminosite -> robustesse a l'eclairage
    layers.RandomContrast(0.2),     # +/- contraste
], name="data_augmentation")

# Modele de base pre-entraine, GELE (feature extraction)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,       # on retire la tete de classification ImageNet
    weights="imagenet",
)
base_model.trainable = False  # on gele les poids -> transfer learning

model = tf.keras.Sequential([
    layers.Input(shape=IMG_SIZE + (3,)),
    data_augmentation,
    # Pretraitement MobileNetV2 : ramene les pixels [0,255] -> [-1,1].
    # Integre dans le modele -> la demo webcam pourra envoyer l'image brute.
    layers.Rescaling(1.0 / 127.5, offset=-1),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    loss=losses.SparseCategoricalCrossentropy(),
    optimizer=optimizers.Adam(learning_rate=1e-3),
    metrics=["accuracy"],
)
model.summary()

# ------------------------------------------------------------------
# 3. Callbacks (suivi + anti-overfitting)
# ------------------------------------------------------------------
early_stopping = callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
)
tensorboard_cb = callbacks.TensorBoard(log_dir="logs/baseline")

# ------------------------------------------------------------------
# 4. Entrainement
# ------------------------------------------------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stopping, tensorboard_cb],
    class_weight=class_weight,
    verbose=2,
)

# ------------------------------------------------------------------
# 5. Sauvegarde du modele
# ------------------------------------------------------------------
model.save("models/modele_baseline.keras")
print("\nModele sauvegarde : models/modele_baseline.keras")

# ------------------------------------------------------------------
# 6. Courbes d'apprentissage (train vs val) -> pour le rapport
# ------------------------------------------------------------------
os.makedirs("rapport", exist_ok=True)
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label="Train")
plt.plot(val_acc, label="Validation")
plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(loss, label="Train")
plt.plot(val_loss, label="Validation")
plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()
plt.tight_layout()
plt.savefig("rapport/courbes_baseline.png", dpi=120)
print("Courbes sauvegardees : rapport/courbes_baseline.png")

# ------------------------------------------------------------------
# 7. Matrice de confusion sur la validation -> pour le rapport
# ------------------------------------------------------------------
y_true = np.concatenate([y.numpy() for _, y in val_ds])
y_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)

cm = confusion_matrix(y_true, y_pred)
print("\nMatrice de confusion (validation) :")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(cmap="Blues", ax=ax, xticks_rotation=45)
plt.title("Matrice de confusion - Baseline (validation)")
plt.tight_layout()
plt.savefig("rapport/matrice_confusion_baseline.png", dpi=120)
print("Matrice sauvegardee : rapport/matrice_confusion_baseline.png")

val_loss_final, val_acc_final = model.evaluate(val_ds, verbose=0)
print(f"\n=== RESULTAT BASELINE ===")
print(f"Accuracy validation : {val_acc_final:.4f}")
print(f"Loss validation     : {val_loss_final:.4f}")
