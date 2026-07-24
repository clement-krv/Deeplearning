# Journal d'expérimentation — Reconnaissance d'objets

> Ce journal documente la chronologie des essais, les échecs et les solutions.
> Il est la matière première du **rapport PDF** (barème : démarche scientifique = 6 pts).
> On remplit une entrée à **chaque expérience** (archi testée, hyperparamètres, résultat, analyse).

---

## Contexte

- **Objets à reconnaître :** mes AirPods (gravure « CK »), mon iPhone (coque spécifique), ma montre (cadran analogique + bracelet métal).
- **Classes :** `mes_airpods`, `mon_iphone`, `ma_montre`, `fond_autre` (fond vide + intrus : autres airpods/montres/coques).
- **Modèle de base :** MobileNetV2 (léger → adapté au CPU et à une démo webcam fluide).
- **Environnement :** conda `tf_cpu`, TensorFlow 2.21 CPU (pas de GPU).

## Hypothèses et risques identifiés AVANT de commencer

1. **Distinction fine (fine-grained).** On ne sépare pas des objets très différents mais « mon objet » vs « objet quasi identique ». Risque élevé de confusion.
2. **Gravure « CK » ≈ invisible.** MobileNetV2 travaille en 224×224. À distance webcam, la gravure occupe quelques pixels → le modèle ne pourra probablement pas s'appuyer dessus. **À vérifier expérimentalement.** Piste : photos macro/gros plan.
3. **Petit dataset maison** → risque d'**overfitting**. Parades prévues : data augmentation, Dropout, Early Stopping, fine-tuning léger.
4. **Déséquilibre des classes** possible si on ne collecte pas le même nombre de photos par classe → à surveiller.

---

## Entrée 0 — Mise en place (setup)

- **Date :** 2026-07-23
- **Actions :** création de l'environnement, structure du projet, scripts de test webcam (`00_test_webcam.py`) et de collecte (`01_collecte_donnees.py`). OpenCV 5.0.0 installé et validé.
- **Prochain pas :** collecter le dataset (~150-250 photos/classe, angles/fonds/lumières variés + gros plans).

## Entrée 1 — Baseline Transfer Learning

- **Date :** 2026-07-23
- **Dataset :** 802 images, ~200/classe (642 train / 160 validation, split 80/20).
- **Archi :** MobileNetV2 (ImageNet) **gelé** + data augmentation (flip/rotation/zoom) + Rescaling [-1,1] + GlobalAveragePooling → Dropout(0.2) → Dense(4, softmax). 5 124 paramètres entraînables seulement.
- **Hyperparamètres :** Adam lr=1e-3, batch=32, epochs=20, EarlyStopping(val_loss, patience=5).
- **Résultat :** train acc ~99 % / **val acc 98,1 %** (val loss 0,06). Early stopping a restauré l'epoch 19.
- **Courbes :** `rapport/courbes_baseline.png` — train et val quasi superposées → **pas d'overfitting visible**.
- **Matrice de confusion :** `rapport/matrice_confusion_baseline.png` — 3 erreurs / 160 (2 fond→montre, 1 fond→airpods). **mes_airpods 44/44**, aucune confusion apparente avec les AirPods non gravés.

- **Analyse critique :**
  1. Score suspicieusement élevé → forte suspicion de **fuite de données** : les images proviennent de captures en rafale/vidéo (frames quasi identiques). Le split aléatoire place des quasi-jumelles en train ET en validation → l'accuracy de validation est **gonflée** et ne reflète pas la performance réelle.
  2. La distinction AirPods gravés vs non gravés semble « résolue » sur la validation, mais c'est **peu fiable** pour la même raison. Le vrai test = webcam en conditions réelles.
- **Décision / prochain pas :** construire la **démo webcam temps réel** (`04_demo_temps_reel.py`) pour tester sur des vues nouvelles, notamment le cas AirPods gravés vs non gravés. Puis, si besoin : split propre par vidéo (anti-fuite), fine-tuning, gros plans supplémentaires.

## Entrée 2 — … (test webcam réel, fine-tuning, split anti-fuite, etc.)
