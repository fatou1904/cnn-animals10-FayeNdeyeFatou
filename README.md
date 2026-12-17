CNN de zéro vs transfert d'apprentissage : Animals-10
Objectif

Comparer un CNN entraîné de zéro (famille A) et un ResNet-18 préentraîné à base gelée (famille B) sur les 10 classes d'Animals-10.

Environnement
Matériel : GPU Tesla T4 (Kaggle)
Versions : voir requirements.txt (torch 2.11.0, torchvision 0.26.0, scikit-learn 1.6.1)
Données
Source : Animals-10 (Kaggle, alessiocorrado99/animals10), téléchargé avec KaggleHub. Version : dernière disponible à la date d'exécution (décembre 2026).
26 179 images, 10 classes (dossier raw-img), classes déséquilibrées (4 863 chiens contre 1 446 éléphants).
Split stratifié 70 / 15 / 15 : 18 325 / 3 927 / 3 927 images, graine 42. Fichiers : artifacts/split.csv et artifacts/class_to_idx.json.
Limite : les doublons de contenu ne sont pas détectés (seuls les fichiers sont vérifiés). Des étiquettes incorrectes existent dans le corpus.
Protocole
Mêmes partitions pour toutes les expériences ; le test n'est utilisé qu'une fois, sur les deux modèles retenus.
Images 224x224, batch size 32. Augmentation (recadrage aléatoire 80-100 %, retournement horizontal, légère variation de luminosité et de contraste) sur le train uniquement ; validation et test déterministes (Resize 256, CenterCrop 224, normalisation ImageNet).
10 époques maximum, arrêt anticipé (patience 3), meilleur checkpoint selon le F1 macro de validation.
Graines : 42 pour A2, A2b et les recherches de learning rate ; non fixées pour A1, B1 et B2.
Modèles
A : 3 blocs Conv-BatchNorm-ReLU-MaxPool (32, 64, 128 canaux), AdaptiveAvgPool, Dropout 0,3, Linear 128 -> 10 (94 986 paramètres).
B : ResNet-18 (ResNet18_Weights.IMAGENET1K_V1), base gelée et maintenue en mode eval (BatchNorm figées), tête Dropout 0,3 + Linear 512 -> 10 (5 130 paramètres entraînables).
Lancer les expériences

Exécuter les cellules du notebook dans l'ordre : données et partitions, transformations et DataLoader, modèles, fonctions (train_one_epoch, evaluate, compute_metrics, fit), puis les cellules A1, A2, A2b, B1, B2. Paramètres à modifier : optimiseur et lr. Les checkpoints (*_best.pt) sont régénérés par ces cellules et ne sont pas versionnés.

Sélection et test

Une configuration par famille est choisie sur le F1 macro de validation : A2b (Adam, lr 3e-3) et B2 (Adam, lr 1e-3). Les checkpoints sont rechargés avec charger_et_tester et évalués sur les mêmes images de test.

Résultats
Expérience	Famille	Optimiseur	lr	Paramètres	Meilleure époque	F1 val	Durée (min)
A1	CNN de zéro	SGD (0,9)	0,01	94 986	5	0,376	21,5
A2	CNN de zéro	Adam	0,001	94 986	9	0,490	26,9
A2b	CNN de zéro	Adam	0,003	94 986	10	0,541	26,5
B1	Transfert	SGD (0,9)	0,01	5 130	5	0,952	18,8
B2	Transfert	Adam	0,001	5 130	2	0,956	11,8
Modèle (test)	Loss	Accuracy	Précision macro	Rappel macro	F1 macro
A (A2b)	1,263	0,576	0,636	0,520	0,553
B (B2)	0,132	0,958	0,958	0,950	0,954

Détails : results/ (historiques, métriques par classe, courbes, matrices de confusion, erreurs).

Analyse

Le transfert d'apprentissage converge plus vite et bien plus haut que le CNN de zéro, avec 5 130 paramètres entraînables au lieu de 94 986 : B2 atteint 0,956 de F1 de validation dès l'époque 2, en environ 12 minutes. Le CNN de zéro atteint au mieux 0,541 et atteint son maximum tard (époque 9 ou 10), donc le budget de 10 époques l'a limité. Pour A, Adam fait mieux que SGD sur ces runs ; pour B, l'écart entre B1 et B2 (0,004) est trop faible pour conclure. Au test, A prédit trop souvent « Chien » (hypothèse : classe majoritaire), tandis que B dépasse 0,90 de F1 sur toutes les classes, ses confusions concernant des animaux proches (Vache, Cheval, Mouton). Trois des cinq erreurs examinées semblent dues à des étiquettes incorrectes du corpus.

Limites et améliorations

Une seule graine pour la plupart des runs ; les calculs GPU ne sont pas strictement déterministes, donc deux runs avec la même graine peuvent différer légèrement. La recherche de learning rate est limitée à 3 époques et n'a porté que sur Adam. La validation de A2b oscille fortement d'une époque à l'autre, donc l'avantage de lr 3e-3 sur 1e-3 reste à confirmer. Un seul test par modèle. Pistes : plusieurs graines, scheduler et entraînement plus long pour A, nettoyage des étiquettes, loss pondérée, fine-tuning du dernier bloc pour B.