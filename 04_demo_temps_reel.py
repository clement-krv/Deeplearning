"""
04 - Demo temps reel (webcam)
-----------------------------
Charge le modele entraine et affiche en direct, sur le flux webcam, la classe
predite + le pourcentage de confiance. C'est la demonstration attendue pour la
soutenance (3 pts).

Commande : python 04_demo_temps_reel.py

Touche 'q' pour quitter.

Note : le pretraitement MobileNetV2 (Rescaling [-1,1]) est integre dans le
modele -> on lui envoie directement l'image redimensionnee en 224x224.
IMPORTANT : OpenCV lit en BGR, le modele attend du RGB -> on convertit.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import cv2
import tensorflow as tf

MODELE = "models/modele_baseline.keras"
FICHIER_CLASSES = "models/classes.txt"
IMG_SIZE = (224, 224)
SEUIL_CONFIANCE = 0.60   # en dessous, on affiche "incertain"

# Chargement du modele et des noms de classes (dans le meme ordre qu'a l'entrainement)
model = tf.keras.models.load_model(MODELE)
with open(FICHIER_CLASSES, encoding="utf-8") as f:
    class_names = [ligne.strip() for ligne in f if ligne.strip()]
print("Classes :", class_names)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("ERREUR : impossible d'ouvrir la webcam.")
    raise SystemExit(1)

print("Demo en cours. Appuie sur 'q' pour quitter.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Pretraitement de l'image pour le modele
    img = cv2.resize(frame, IMG_SIZE)                 # 224x224
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)        # BGR (OpenCV) -> RGB (modele)
    img = np.expand_dims(img, axis=0).astype("float32")  # (1, 224, 224, 3)

    # Prediction
    proba = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(proba))
    confiance = float(proba[idx])
    classe = class_names[idx]

    # Affichage
    if confiance >= SEUIL_CONFIANCE:
        texte = f"{classe} : {confiance*100:.1f}%"
        couleur = (0, 255, 0)
    else:
        texte = f"incertain ({classe} {confiance*100:.1f}%)"
        couleur = (0, 165, 255)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (0, 0, 0), -1)
    cv2.putText(frame, texte, (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, couleur, 2)

    # Petit histogramme des probabilites de chaque classe
    for i, nom in enumerate(class_names):
        y = 70 + i * 25
        largeur = int(proba[i] * 200)
        cv2.rectangle(frame, (10, y), (10 + largeur, y + 18), (255, 200, 0), -1)
        cv2.putText(frame, f"{nom} {proba[i]*100:.0f}%", (220, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Demo reconnaissance - 'q' pour quitter", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Demo terminee.")
