# Plan de présentation (à coller dans Gamma)

> Astuce Gamma : dans "Coller du texte / Paste in text", colle le contenu ci-dessous.
> Chaque `##` = une diapo. Garde ~12-14 slides pour une soutenance de partiel (~10 min).
> Remplace les [À COMPLÉTER] par tes chiffres finaux après le test campus.

---

## 1. Titre
Reconnaissance d'objets du quotidien en temps réel
Projet Frameworks Deep Learning — ESGI 4A Mastère
[Ton nom] — [Date de soutenance]

## 2. Contexte & objectif
- Créer un système qui reconnaît des objets en direct via webcam
- 3 objets personnels : AirPods, iPhone, montre + une classe "Fond/Autre"
- Contrainte : peu de données → ne pas partir de zéro
- Approche imposée : Transfer Learning + Fine-Tuning

## 3. Les objets & la collecte de données
- 3 objets + classe "fond_autre" (anti faux positifs)
- Dataset maison capturé à la webcam : ~1480 images
  (AirPods 301, iPhone 301, Montre 334, Fond 547)
- Mode "capture continue" (~4 img/s) en tournant l'objet
- Variété volontaire : angles, distances, fonds, lumières
- Classes rééquilibrées via class_weight (le fond était sur-représenté)

## 4. Pourquoi le Transfer Learning ?
- Entraîner un CNN de zéro = millions d'images + GPU + semaines
- On réutilise MobileNetV2, déjà entraîné sur ImageNet (1,4 M images)
- Il sait déjà détecter formes/textures → on réutilise ce savoir
- MobileNetV2 choisi car LÉGER → adapté au CPU et au temps réel

## 5. L'architecture du modèle
- Entrée 224x224x3
- Data Augmentation (flip, rotation, zoom, luminosité, contraste)
- Rescaling [-1,1] (prétraitement MobileNetV2 intégré)
- MobileNetV2 gelé (feature extractor)
- GlobalAveragePooling → Dropout(0.2) → Dense(4, softmax)
- 2 phases : (1) tête seule, (2) fine-tuning des couches profondes

## 6. Démarche expérimentale (le cœur du projet)
- Le Deep Learning est empirique : le 1er modèle est rarement le bon
- J'ai tenu un journal de bord de tous mes essais et échecs
- 3 grands problèmes rencontrés et résolus (slides suivantes)

## 7. Échec n°1 : l'ambition "mon instance exacte"
- Objectif initial : distinguer MES AirPods (gravure "CK") des autres
- Constat : la gravure fait quelques pixels en 224x224 → invisible
- + aucun contre-exemple disponible (pas d'autres AirPods/iPhone)
- Solution : recadrage vers reconnaissance PAR CATÉGORIE
- Leçon : adapter l'objectif aux contraintes réelles du terrain

## 8. Échec n°2 : des scores trop beaux (fuite de données)
- Validation à ~98 % dès la baseline… suspect
- Cause : images issues de capture continue = frames quasi identiques
- Le split aléatoire met des quasi-jumelles en train ET validation
- → métriques optimistes (data leakage)
- Leçon : ne pas croire l'accuracy sur parole, tester en conditions réelles

## 9. Échec n°3 : les faux positifs
- "Rien" devant la caméra → prédit "montre"
- Solution : enrichir la classe fond_autre (fonds/lumières variés)
- Effet de bord : iPhone tenu de loin → confondu avec fond
- Cause : l'objet trop petit, le décor (type fond) domine
- Solution : tenir l'objet près de la caméra + augmentation

## 10. Les solutions techniques mobilisées
- Data Augmentation (flip/rotation/zoom/luminosité/contraste)
- Dropout (anti-overfitting)
- Early Stopping (arrêt auto sur val_loss)
- Fine-Tuning (dégel de 19 couches profondes, LR très faible 1e-5, BatchNorm gelées)
- class_weight (compense le déséquilibre des classes)
- Enrichissement ciblé du dataset

## 11. Résultats
- Baseline (MobileNetV2 gelé) : val accuracy ~94,9 %
- Après fine-tuning : val accuracy ~97,6 %, loss 0,10
- Matrice de confusion : 7 erreurs / 296, toutes les classes > 96 %
  (Fond 108/111, Montre 63/64, AirPods 61/62, iPhone 57/59)
- Honnêteté : scores encore un peu optimistes (fuite de données résiduelle)
- [Capture : rapport/courbes_finetuning.png]
- [Capture : rapport/matrice_confusion_finetuning.png]

## 12. Démonstration live
- Reconnaissance en temps réel via webcam (OpenCV)
- Script de démo épuré : affiche juste le nom de l'objet, rien sur le fond
- [DÉMO EN DIRECT] — tenir les objets près de la caméra

## 13. Limites du système
- Reconnaissance de CATÉGORIE, pas d'instance exacte (pas la gravure CK)
- Petits objets (AirPods) : difficiles à distance -> les rapprocher
- Domain shift : entraîné à la maison, sensible à un nouvel environnement
- Métriques de validation optimistes (fuite de données)
- Dépend du cadrage (l'objet doit être bien visible dans l'image)

## 14. Conclusion & perspectives
- Transfer Learning + Fine-Tuning = très efficace avec peu de données
- La démarche empirique (essais/échecs/analyse) est le vrai apprentissage
- Pistes : split propre par vidéo, plus de données, détection (YOLO) pour localiser l'objet
- Merci — questions ?
