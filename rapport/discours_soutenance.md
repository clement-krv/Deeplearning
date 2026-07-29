# Discours de soutenance (ce que tu dis, diapo par diapo)

> ~10 min de présentation. Parle naturellement, ne lis pas mot à mot.
> Les [chiffres] sont à ajuster après ton test campus.

---

## Slide 1 — Titre
« Bonjour, je vais vous présenter mon projet de reconnaissance d'objets du quotidien en temps réel, réalisé avec TensorFlow et un modèle pré-entraîné. »

## Slide 2 — Contexte & objectif
« L'objectif était de construire un système capable d'identifier, en direct via une webcam, plusieurs de mes objets personnels. J'ai choisi trois objets — mes AirPods, mon iPhone et une montre — plus une classe "fond" pour éviter que le modèle voie un objet quand il n'y en a pas. La contrainte principale : peu de données. On m'a donc demandé de ne pas partir de zéro, mais d'utiliser du transfer learning. »

## Slide 3 — Les objets & la collecte
« J'ai constitué mon propre dataset à la webcam : environ 1480 images au total (300 AirPods, 300 iPhone, 334 montre, 547 fond). Pour aller vite, j'ai codé un mode de capture continue qui prend ~4 images par seconde pendant que je tourne l'objet. J'ai volontairement varié les angles, les distances, les fonds et l'éclairage — c'est ce qui rend le modèle robuste. Comme la classe "fond" était plus fournie, j'ai rééquilibré avec une pondération des classes (class_weight). »

## Slide 4 — Pourquoi le Transfer Learning
« Entraîner un réseau de neurones convolutif à partir de zéro demande des millions d'images et beaucoup de calcul. À la place, j'ai réutilisé MobileNetV2, un modèle déjà entraîné sur ImageNet — plus d'un million d'images. Il sait déjà reconnaître des formes et des textures ; je réutilise ce savoir. J'ai choisi MobileNetV2 parce qu'il est léger, donc adapté à mon PC sans GPU et à une démo temps réel fluide. »

## Slide 5 — Architecture
« Concrètement : l'image entre en 224 par 224. Je passe d'abord par une couche de data augmentation, puis un rescaling qui adapte les pixels au format attendu par MobileNetV2. Ensuite MobileNetV2, gelé, joue le rôle d'extracteur de caractéristiques. Enfin, ma petite tête de classification : un GlobalAveragePooling, un Dropout, et une couche Dense softmax à 4 sorties. J'ai travaillé en deux temps : d'abord entraîner uniquement la tête, puis faire du fine-tuning. »

## Slide 6 — Démarche expérimentale
« Le cœur du projet, c'est la démarche. Le deep learning est empirique : mon premier modèle était loin d'être parfait. J'ai tenu un journal de bord de tous mes essais et échecs. Je vais vous présenter les trois principaux problèmes que j'ai rencontrés et comment je les ai résolus. »

## Slide 7 — Échec 1 : l'instance exacte
« Au départ, je voulais un truc très ambitieux : distinguer MES AirPods, qui ont une gravure "CK", d'AirPods identiques sans gravure. J'ai vite compris que c'était impossible ici : à 224 pixels, la gravure ne fait que quelques pixels, elle est invisible pour le modèle. Et je n'avais pas d'autres AirPods pour lui montrer des contre-exemples. J'ai donc recadré vers une reconnaissance par catégorie d'objet. La leçon : adapter son objectif aux contraintes réelles. »

## Slide 8 — Échec 2 : la fuite de données
« Deuxième surprise : dès la première version, j'avais 98 % en validation. Trop beau. En analysant, j'ai compris : comme mes images viennent d'une capture continue, beaucoup se ressemblent énormément. Le découpage aléatoire entraînement/validation met donc des quasi-jumelles des deux côtés — le modèle a quasiment déjà vu les images de validation. C'est ce qu'on appelle une fuite de données. La leçon : ne jamais croire l'accuracy sur parole, et tester en conditions réelles. »

## Slide 9 — Échec 3 : les faux positifs
« Troisième problème, découvert en testant à la webcam : quand il n'y avait rien, le modèle disait "montre". J'ai enrichi la classe "fond" avec plein de décors et de lumières variés — ça a corrigé le souci. Mais effet de bord : quand je montrais l'iPhone à bout de bras, il le confondait avec le fond, parce que l'objet était trop petit et que mon corps remplissait l'image. Solution : tenir l'objet plus près de la caméra, et l'augmentation de données. »

## Slide 10 — Les solutions
« Pour lutter contre le surapprentissage et gagner en robustesse, j'ai utilisé : la data augmentation — le modèle voit des variantes en luminosité, rotation, zoom ; le Dropout, qui désactive des neurones au hasard ; l'Early Stopping, qui arrête l'entraînement dès que ça ne s'améliore plus en validation ; et enfin le fine-tuning, où je dégèle les dernières couches de MobileNetV2 avec un taux d'apprentissage très faible pour affiner sans tout casser. »

## Slide 11 — Résultats
« Résultat : ma baseline avec MobileNetV2 gelé atteint environ 94,9 % en validation. Après fine-tuning, je monte à 97,6 %, avec seulement 7 erreurs sur 296 images de validation, et toutes les classes au-dessus de 96 %. Attention, je reste honnête : ces chiffres sont encore un peu optimistes à cause de la fuite de données dont j'ai parlé. Voici les courbes TensorBoard : train et validation restent proches, donc pas d'overfitting marqué. »

## Slide 12 — Démo
« Passons à la démonstration en direct. » [Lancer 05_demo_finale.py — affichage épuré. Montrer chaque objet PRÈS de la caméra (surtout les AirPods, qui sont petits). Montrer le "rien" → rien ne s'affiche.]

## Slide 13 — Limites
« Mon système reconnaît la catégorie d'objet, pas l'instance exacte : il ne voit pas la gravure. Les petits objets comme les AirPods sont plus durs à reconnaître de loin, il faut les rapprocher de la caméra. Il est aussi sensible au changement d'environnement — le fameux domain shift. Et mes métriques de validation restent un peu optimistes à cause de la fuite de données. »

## Slide 14 — Conclusion
« Pour conclure : le transfer learning et le fine-tuning permettent d'obtenir de bons résultats avec très peu de données. Mais le vrai apprentissage de ce projet, ça a été la démarche empirique : essayer, échouer, analyser, corriger. Comme pistes d'amélioration : un découpage propre par vidéo pour des métriques honnêtes, plus de données, et pourquoi pas passer à de la détection type YOLO pour localiser l'objet dans l'image. Merci, je suis prêt pour vos questions. »
