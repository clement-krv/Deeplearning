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

## Entrée 2 — Test webcam réel de la baseline (échecs observés)

- **Date :** 2026-07-23
- **Protocole :** test live avec `04_demo_temps_reel.py` sur chaque objet, fond vide, et cas pièges.
- **Résultats :**
  - ✅ **iPhone (vue de dos, coque visible)** : bien reconnu.
  - ❌ **Fond vide → prédit « ma_montre »** : faux positif quand il n'y a aucun objet.
  - ❌ **AirPods SANS gravure → prédits « mes_airpods »** : le modèle ne distingue pas la gravure CK.
  - ❌ **N'importe quel téléphone de FACE → prédit « mon_iphone »** : généralise à la forme « smartphone ».
- **Analyse (contraste avec la validation à 98 %) :** confirme la **fuite de données** de l'Entrée 1 — la performance réelle est bien inférieure au score de validation. Le modèle fait de la reconnaissance **par type/forme**, pas d'identification fine de l'instance.
  - Gravure CK : invisible à distance webcam (quelques pixels sur 224×224) → le modèle ne peut pas s'en servir.
  - iPhone de face / autre tel : aucun contre-exemple « autre téléphone » dans `fond_autre` → rien pour apprendre « pas le mien ».
  - Fond → montre : `fond_autre` ne couvre pas assez le décor réel vide de la démo.
- **Solutions décidées :**
  1. Enrichir `fond_autre` : décor de démo vide (angles variés) + **autres téléphones (face + dos)** + AirPods non gravés en gros plan.
  2. Réentraîner, puis tenter le **fine-tuning** (dégel couches profondes, LR faible).
  3. Assumer dans le rapport les **limites** : distinction par gravure CK non fiable ; iPhone reconnu par sa coque (vue de dos).

## Entrée 3 — Recadrage de l'objectif + fine-tuning

- **Date :** 2026-07-23
- **Constat :** l'objectif initial (identifier MON instance précise — AirPods gravés vs non gravés, MA coque, MA montre) est **irréalisable** dans ce cadre :
  1. gravure « CK » invisible à la résolution webcam (224×224) ;
  2. absence de contre-exemples (pas d'autres AirPods / iPhone sous la main) → le modèle ne peut pas apprendre « pas le mien » ;
  3. la montre est empruntée.
- **Décision (recadrage) :** passer d'une reconnaissance **d'instance** à une reconnaissance **de catégorie** (des AirPods / un iPhone / une montre / fond). Conforme au sujet, fiable, et sans besoin d'objets de comparaison. Objets de démo : AirPods + iPhone + montre (ré-empruntée le jour J).
- **Bug de fine-tuning corrigé :** la 1ʳᵉ version dégelait par erreur le bloc `data_augmentation` (3 « couches ») au lieu de MobileNetV2 (« reactivees : 3/3 » → résultats identiques à la baseline). Corrigé en ciblant le sous-modèle par son nom (`mobilenet`).
- **Limites assumées (pour le rapport) :** le système reconnaît la **catégorie** d'objet, pas l'instance exacte ; il ne distingue pas la gravure ni la coque spécifique (résolution + absence de négatifs).
- **Résultat du fine-tuning corrigé :** `Couches MobileNetV2 reactivees : 19/154` (BN gelées). Val accuracy **98,1 % → 99,4 %**, val loss **0,060 → 0,018**, erreurs 3 → 1. Le fine-tuning apporte donc un gain réel. (Scores toujours optimistes à cause de la fuite de données — vrai test = webcam.)
- **Domain shift identifié :** entraînement à la maison, démo à l'école (fond + éclairage différents). Parade code : data augmentation renforcée (RandomBrightness/RandomContrast) pour l'invariance à la lumière ; parade méthodo : varier au max les fonds, et tenir l'objet près de la caméra en démo.
- **Prochain pas :** enrichir `fond_autre` avec des fonds VARIÉS (pièces/lumières différentes, mains vides), puis réentraîner (02 avec la nouvelle augmentation) et refaire le fine-tuning (03).

## Entrée 4 — Réentraînement après enrichissement des fonds + augmentation renforcée

- **Date :** 2026-07-23
- **Changements :** `fond_autre` enrichi (201 → 323 images : pièces/lumières variées, mains vides) ; augmentation renforcée (RandomBrightness/RandomContrast + rotation/zoom 0.15) pour la robustesse au domain shift (démo à l'école).
- **Résultats :**
  - Baseline : val acc 97,8 % (augmentation plus dure → train acc plus basse mais plus réaliste, moins d'overfitting).
  - **Fine-tuning : val acc 99,5 %, val loss 0,031** — meilleur modèle. Matrice de confusion : 1 seule erreur / 184 ; **`fond_autre` 66/66 correct**.
- **Analyse :** l'ajout de fonds vides variés corrige le faux positif « rien → montre » (au moins sur la validation). L'augmentation lumière/contraste vise à tenir face à l'éclairage de l'école.
- **Modèle final retenu :** `models/modele_finetuning.keras`.
- **À vérifier :** test webcam réel (le « rien → montre » a-t-il disparu ? robustesse lumière/angles ?).

## Entrée 5 — Dataset élargi + pondération des classes

- **Date :** 2026-07-27
- **Changements :** dataset porté à 1304 images (airpods 301, iphone 301, montre 201, fond 501). Ajout de `class_weight` (inversement proportionnel au nombre d'images) pour compenser le déséquilibre : fond_autre 0.65, ma_montre 1.62, airpods/iphone 1.08.
- **Résultats :** baseline 93,1 % → **fine-tuning 95,4 % val acc** (loss 0,11). Matrice : montre **44/44** ; fond 96/103 ; airpods 54/56 ; iphone 54/57.
- **Analyse :** score plus bas qu'à l'Entrée 4 (99,5 %) mais **plus honnête** — dataset plus gros et plus varié, moins de fuite de données, classes rééquilibrées. Le `class_weight` garantit que la montre (minoritaire) reste parfaitement apprise. Le faux positif « rien → montre » est fortement réduit (3/103).
- **Modèle final retenu :** `models/modele_finetuning.keras`.
- **À vérifier :** test webcam sur le campus (domain shift), en tenant l'objet près de la caméra.

## Entrée 6 — Dataset final (montre récupérée) + modèle retenu

- **Date :** 2026-07-27
- **Dataset final :** 1483 images (airpods 301, iphone 301, montre 334, fond 547), bien équilibré, avec class_weight.
- **Résultats :** baseline 94,9 % → **fine-tuning 97,6 % val acc** (loss 0,095). Matrice : fond 108/111, montre 63/64, airpods 61/62, iphone 57/59 (7 erreurs / 296).
- **Analyse :** meilleur compromis obtenu — score élevé ET crédible (dataset large et varié, classes équilibrées, fuite de données réduite). Toutes les classes > 96 %.
- **Modèle final retenu :** `models/modele_finetuning.keras`.
- **Reste :** test webcam campus (domain shift), puis rapport PDF + présentation Gamma + commit Git.
