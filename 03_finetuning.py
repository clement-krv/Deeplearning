"""
03 - Fine-Tuning
----------------
Etape 2 du transfer learning : apres avoir entraine la tete (02), on DEGELE les
dernieres couches profondes de MobileNetV2 et on poursuit l'entrainement avec un
learning rate TRES FAIBLE. But : ajuster subtilement les filtres pre-entraines a
nos objets specifiques (sans tout casser).

Prerequis : avoir lance 02_entrainement.py (models/modele_baseline.keras existe).

Sortie :
  - models/modele_finetuning.keras
  - rapport/courbes_finetuning.png
  - rapport/matrice_confusion_finetuning.png
  - logs/finetuning/  (TensorBoard)

Commande : python 03_finetuning.py
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import losses, optimizers, callbacks
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

DOSSIER_DATASET = "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
SEED = 123
N_COUCHES_DEGELEES = 30    # nombre de dernieres couches de MobileNetV2 a reactiver

# ------------------------------------------------------------------
# 1. Rechargement des memes donnees qu'a l'entrainement (meme seed)
# ------------------------------------------------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    DOSSIER_DATASET, validation_split=0.2, subset="training",
    seed=SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int")
val_ds = tf.keras.utils.image_dataset_from_directory(
    DOSSIER_DATASET, validation_split=0.2, subset="validation",
    seed=SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int")
class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes :", class_names)

# Pondération des classes (compense le déséquilibre du dataset)
compte = {}
for i, nom in enumerate(class_names):
    compte[i] = len([f for f in os.listdir(os.path.join(DOSSIER_DATASET, nom))
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))])
total_images = sum(compte.values())
class_weight = {i: total_images / (num_classes * n) for i, n in compte.items()}
print("Pondération des classes :",
      {class_names[i]: round(w, 2) for i, w in class_weight.items()})

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# ------------------------------------------------------------------
# 2. Chargement du modele baseline + degel partiel
# ------------------------------------------------------------------
model = tf.keras.models.load_model("models/modele_baseline.keras")

# On retrouve le sous-modele MobileNetV2 par son NOM.
# (Attention : le bloc data_augmentation est aussi un "Model" -> on doit cibler
#  explicitement mobilenet, sinon on degele le mauvais bloc.)
base_model = None
for couche in model.layers:
    if "mobilenet" in couche.name.lower():
        base_model = couche
        break
if base_model is None:
    raise RuntimeError("MobileNetV2 introuvable dans le modele.")

base_model.trainable = True
# On gele tout sauf les N dernieres couches...
for couche in base_model.layers[:-N_COUCHES_DEGELEES]:
    couche.trainable = False
# ...et on GARDE GELEES toutes les BatchNormalization (bonne pratique en fine-tuning :
# leurs statistiques pre-entrainees ne doivent pas etre perturbees par notre petit dataset).
for couche in base_model.layers:
    if isinstance(couche, tf.keras.layers.BatchNormalization):
        couche.trainable = False

entrainables = sum(1 for c in base_model.layers if c.trainable)
print(f"Couches MobileNetV2 reactivees : {entrainables} / {len(base_model.layers)}")

# ------------------------------------------------------------------
# 3. Recompilation avec un LEARNING RATE TRES FAIBLE
# ------------------------------------------------------------------
# 1e-5 (100x plus petit qu'a l'entrainement) : on ajuste finement sans tout casser.
model.compile(
    loss=losses.SparseCategoricalCrossentropy(),
    optimizer=optimizers.Adam(learning_rate=1e-5),
    metrics=["accuracy"],
)

early_stopping = callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True, verbose=1)
tensorboard_cb = callbacks.TensorBoard(log_dir="logs/finetuning")

# ------------------------------------------------------------------
# 4. Entrainement (fine-tuning)
# ------------------------------------------------------------------
history = model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS,
    callbacks=[early_stopping, tensorboard_cb],
    class_weight=class_weight, verbose=2)

model.save("models/modele_finetuning.keras")
print("\nModele sauvegarde : models/modele_finetuning.keras")

# ------------------------------------------------------------------
# 5. Courbes + matrice de confusion (pour le rapport)
# ------------------------------------------------------------------
os.makedirs("rapport", exist_ok=True)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Accuracy (fine-tuning)"); plt.xlabel("Epoch"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Loss (fine-tuning)"); plt.xlabel("Epoch"); plt.legend()
plt.tight_layout()
plt.savefig("rapport/courbes_finetuning.png", dpi=120)

y_true = np.concatenate([y.numpy() for _, y in val_ds])
y_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)
cm = confusion_matrix(y_true, y_pred)
print("\nMatrice de confusion (validation) :")
print(cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(cmap="Blues", ax=ax, xticks_rotation=45)
plt.title("Matrice de confusion - Fine-tuning (validation)")
plt.tight_layout()
plt.savefig("rapport/matrice_confusion_finetuning.png", dpi=120)

val_loss_final, val_acc_final = model.evaluate(val_ds, verbose=0)
print(f"\n=== RESULTAT FINE-TUNING ===")
print(f"Accuracy validation : {val_acc_final:.4f}")
print(f"Loss validation     : {val_loss_final:.4f}")
