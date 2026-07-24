"""
01 - Collecte du dataset via webcam
-----------------------------------
Capture des photos de tes objets et les range dans dataset/<classe>/.

Commande : python 01_collecte_donnees.py

Commandes clavier (dans la fenetre) :
    ESPACE : capturer 1 photo de la classe courante
    B      : mode rafale (capture 20 photos, ~0.3s d'intervalle) -> bouge l'objet !
    C      : mode CONTINU on/off (capture ~4 images/seconde en continu)
             -> tourne/bouge l'objet lentement pendant l'enregistrement !
    N / P  : classe suivante / precedente
    Q      : quitter

CONSEILS pour un bon dataset (compte pour la note "dataset pertinent") :
  - Vise ~150-250 photos par classe.
  - Varie les ANGLES, les FONDS, la LUMINOSITE, la distance.
  - Fais des GROS PLANS de tes objets (indispensable pour esperer capter
    des details fins comme la gravure "CK" sur les AirPods).
  - Classe 'fond_autre' : arriere-plans vides MAIS AUSSI les "intrus"
    (autres airpods, autres montres, autre coque) pour apprendre au modele
    a repondre "ce n'est pas le tien".
"""
import os
import time
import cv2

# Ordre des classes a collecter
CLASSES = ["mes_airpods", "mon_iphone", "ma_montre", "fond_autre"]
DOSSIER_DATASET = "dataset"


def compter_photos(classe):
    """Nombre de fichiers deja presents dans le dossier d'une classe."""
    chemin = os.path.join(DOSSIER_DATASET, classe)
    return len([f for f in os.listdir(chemin) if f.lower().endswith(".jpg")])


def sauvegarder(frame, classe):
    """Enregistre une image dans dataset/<classe>/ avec un nom unique.

    Le nom est base sur (indice max existant + 1) et non sur le nombre de
    fichiers : ainsi, meme si tu supprimes des photos au milieu, on n'ecrase
    jamais un fichier existant.
    """
    chemin = os.path.join(DOSSIER_DATASET, classe)
    indices = [
        int(f[len(classe) + 1:-4])
        for f in os.listdir(chemin)
        if f.startswith(classe + "_") and f.lower().endswith(".jpg") and f[len(classe) + 1:-4].isdigit()
    ]
    prochain = (max(indices) + 1) if indices else 0
    nom = f"{classe}_{prochain:04d}.jpg"
    cv2.imwrite(os.path.join(chemin, nom), frame)
    return nom


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("ERREUR : impossible d'ouvrir la webcam.")
    raise SystemExit(1)

index_classe = 0
continu = False              # mode capture continue actif ou non
INTERVALLE_CONTINU = 0.25    # secondes entre 2 captures en mode continu (~4 img/s)
dernier_temps = 0.0
print("Collecte demarree. Fenetre active : ESPACE=photo, B=rafale, C=continu, N/P=classe, Q=quitter")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    classe = CLASSES[index_classe]
    total = compter_photos(classe)

    # Mode continu : on capture automatiquement a intervalle regulier
    if continu and (time.time() - dernier_temps) >= INTERVALLE_CONTINU:
        sauvegarder(frame, classe)
        dernier_temps = time.time()

    # Affichage d'informations a l'ecran (sur une copie pour ne pas polluer la sauvegarde)
    apercu = frame.copy()
    cv2.putText(apercu, f"Classe : {classe}  ({total} photos)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(apercu, "ESPACE=photo  B=rafale  C=continu  N/P=classe  Q=quitter", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    if continu:
        # Pastille rouge "REC" quand la capture continue tourne
        cv2.circle(apercu, (apercu.shape[1] - 40, 40), 12, (0, 0, 255), -1)
        cv2.putText(apercu, "REC", (apercu.shape[1] - 110, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Collecte dataset", apercu)

    touche = cv2.waitKey(1) & 0xFF

    if touche == ord("q"):
        break
    elif touche == ord("c"):                       # bascule mode continu
        continu = not continu
        print(f"[{classe}] mode continu : {'ACTIVE - bouge l objet !' if continu else 'arrete'}")
    elif touche == ord(" "):                       # capture simple
        nom = sauvegarder(frame, classe)
        print(f"[{classe}] enregistre : {nom}")
    elif touche == ord("b"):                       # rafale
        print(f"[{classe}] rafale de 20 photos... bouge/tourne l'objet !")
        for _ in range(20):
            ret, frame = cap.read()
            if ret:
                sauvegarder(frame, classe)
            cv2.imshow("Collecte dataset", frame)
            cv2.waitKey(1)
            time.sleep(0.3)
        print(f"[{classe}] rafale terminee ({compter_photos(classe)} photos au total)")
    elif touche == ord("n"):                       # classe suivante
        index_classe = (index_classe + 1) % len(CLASSES)
    elif touche == ord("p"):                       # classe precedente
        index_classe = (index_classe - 1) % len(CLASSES)

cap.release()
cv2.destroyAllWindows()

print("\n=== Bilan de la collecte ===")
for c in CLASSES:
    print(f"  {c:14s} : {compter_photos(c)} photos")
