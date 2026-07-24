"""
01b - Extraction d'images depuis une video
-------------------------------------------
Decoupe une video (filmee au smartphone ou a la webcam) en images et les range
dans dataset/<classe>/. Ideal pour constituer vite un dataset : on filme l'objet
en le tournant sous tous les angles, puis on extrait N images par seconde.

Commande :
    python 01b_extraire_video.py <chemin_video> <classe> [--fps 3]

Exemples :
    python 01b_extraire_video.py C:/videos/airpods1.mp4 mes_airpods
    python 01b_extraire_video.py C:/videos/montre.mov ma_montre --fps 2

Arguments :
    chemin_video : fichier .mp4 / .mov / .avi ...
    classe       : mes_airpods | mon_iphone | ma_montre | fond_autre
    --fps        : nombre d'images a extraire PAR SECONDE de video (defaut 3)

CONSEIL : bouge/tourne l'objet EN CONTINU pendant que tu filmes, et fais
plusieurs videos courtes (fonds/lumieres differents) plutot qu'une seule longue.
Le nom du fichier video est integre au nom des images -> utile plus tard pour
separer train/validation PAR VIDEO et eviter la fuite de donnees.
"""
import os
import sys
import argparse
import cv2

CLASSES = ["mes_airpods", "mon_iphone", "ma_montre", "fond_autre"]
DOSSIER_DATASET = "dataset"


def main():
    parser = argparse.ArgumentParser(description="Extraction d'images depuis une video.")
    parser.add_argument("chemin_video", help="Chemin du fichier video")
    parser.add_argument("classe", choices=CLASSES, help="Classe cible")
    parser.add_argument("--fps", type=float, default=3.0,
                        help="Images a extraire par seconde de video (defaut 3)")
    args = parser.parse_args()

    if not os.path.exists(args.chemin_video):
        print(f"ERREUR : fichier introuvable : {args.chemin_video}")
        sys.exit(1)

    cap = cv2.VideoCapture(args.chemin_video)
    if not cap.isOpened():
        print("ERREUR : impossible de lire la video (codec non supporte ?).")
        sys.exit(1)

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0     # images/seconde de la video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # On garde 1 image toutes les 'pas' images pour atteindre args.fps images/s
    pas = max(1, int(round(fps_video / args.fps)))

    # Prefixe base sur le nom de la video (pour tracer l'origine des images)
    base = os.path.splitext(os.path.basename(args.chemin_video))[0]
    dossier_classe = os.path.join(DOSSIER_DATASET, args.classe)
    os.makedirs(dossier_classe, exist_ok=True)

    deja_presentes = len([f for f in os.listdir(dossier_classe) if f.lower().endswith(".jpg")])
    print(f"Video : {args.chemin_video}")
    print(f"  {fps_video:.1f} fps, {total_frames} images -> 1 image gardee sur {pas} "
          f"(~{args.fps} img/s)")

    i = 0
    extraites = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % pas == 0:
            nom = f"{args.classe}_{base}_{extraites:04d}.jpg"
            cv2.imwrite(os.path.join(dossier_classe, nom), frame)
            extraites += 1
        i += 1

    cap.release()
    print(f"\n{extraites} images extraites dans dataset/{args.classe}/")
    print(f"Total dans cette classe : {deja_presentes + extraites} images")


if __name__ == "__main__":
    main()
