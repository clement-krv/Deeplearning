"""
05 - Demo FINALE (soutenance)
-----------------------------
Version epuree pour la demonstration devant le jury :
  - AUCUNE statistique / histogramme affiche.
  - Affiche uniquement le NOM de l'objet quand il est reconnu
    (AirPods / Montre / iPhone) avec un bandeau propre.
  - N'affiche RIEN quand c'est le fond ou quand le modele est incertain
    (ecran propre).

Commande : python 05_demo_finale.py
Touche 'q' pour quitter.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import cv2
import tensorflow as tf

MODELE = "models/modele_finetuning.keras"
FICHIER_CLASSES = "models/classes.txt"
IMG_SIZE = (224, 224)
SEUIL_CONFIANCE = 0.60   # en dessous -> on n'affiche rien

# Noms "jolis" pour l'affichage. fond_autre -> None = on n'affiche rien.
AFFICHAGE = {
    "mes_airpods": "AirPods",
    "ma_montre": "Montre",
    "mon_iphone": "iPhone",
    "fond_autre": None,
}

# Chargement du modele et des classes
model = tf.keras.models.load_model(MODELE)
with open(FICHIER_CLASSES, encoding="utf-8") as f:
    class_names = [ligne.strip() for ligne in f if ligne.strip()]
print("Classes :", class_names)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("ERREUR : impossible d'ouvrir la webcam.")
    raise SystemExit(1)

print("Demo finale en cours. Appuie sur 'q' pour quitter.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Pretraitement pour le modele
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0).astype("float32")

    # Prediction
    proba = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(proba))
    confiance = float(proba[idx])
    classe = class_names[idx]
    nom_affiche = AFFICHAGE.get(classe)

    # On affiche le bandeau UNIQUEMENT si :
    #   - la classe est un objet (pas fond_autre)
    #   - ET la confiance depasse le seuil
    if nom_affiche is not None and confiance >= SEUIL_CONFIANCE:
        texte = f"{nom_affiche}  {confiance*100:.0f}%"
        # Bandeau vert semi-plein en haut
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 120, 0), -1)
        cv2.putText(frame, texte, (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    cv2.imshow("Demo - reconnaissance d'objets", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Demo terminee.")
