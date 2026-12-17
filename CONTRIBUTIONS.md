# CONTRIBUTIONS PROJET B
 
## J1 :
- Activité 1.1 : Wael
- Activité 1.2 : Paul
- Activité 1.3 : Wael + Paul
- Activité 1.4 : Wael + Paul
- Activité 1.5 : Paul
- Questions de recul :
  1. Une ligne est un avis (titre, contenu, polarité), pas un client ni un produit. C'est l'unité que le modèle doit classer : deux avis du même acheteur peuvent avoir des polarités différentes, et aucun identifiant de client n'est disponible pour les regrouper.
  2. Deux fuites possibles. D'abord, apprendre le vocabulaire TF-IDF sur tout le corpus : 67 967 termes n'existent alors que grâce à la validation et au test. Ensuite, sur le chiffre d'affaires, prévoir le jour J avec `n_invoices` de ce même jour, avec une moyenne mobile sans `shift(1)`, ou avec un découpage aléatoire qui met des jours futurs dans le train.
  3. `roll_mean_7` utilise `shift(1)` pour que la moyenne du jour J ne contienne que les CA de J-7 à J-1, c'est-à-dire ce que l'on connaît la veille. Sans ce décalage, le CA du jour à prévoir entrerait dans la variable explicative.
  4. Un R² négatif sur le test veut dire que le modèle fait pire que prédire la moyenne de la cible sur cette période. Ici, la régression multiple obtient environ −0,03 : elle ne bat pas cette moyenne, même si sa MAE reste proche de la référence naïve.
  5. Les avis négatifs sont un peu plus longs que les positifs (environ 420 caractères contre 390). Cette corrélation ne prouve pas que la longueur cause la mauvaise note : un client mécontent peut simplement écrire plus, et raccourcir le texte ne changerait pas son expérience.
 
## J2 :
- Activité 2.1 : Wael + Paul
- Activité 2.2  : Wael
- Activité 2.3 : Wael
- Activité 2.4 : Wael + Paul
- Activité 2.5 : Paul
- Questions de recul :
  1. La référence naïve est le niveau en dessous duquel un modèle ne sert à rien. Ici elle vaut 0,50. Sans elle, une accuracy de 0,90 n'a pas de point de comparaison, et un pipeline cassé peut passer inaperçu.
  2. C est l'inverse de la force de régularisation. Un C petit pénalise fort les coefficients : le modèle sous-apprend. Un C grand laisse les coefficients libres : le modèle peut coller au train, jusqu'à le mémoriser. La courbe le montre, de 0,001 (0,844 en validation) à 30 (train parfait, validation inchangée).
  3. La standardisation est exigée par les modèles qui comparent des distances ou qui pénalisent les coefficients comme s'ils partageaient une échelle : KNN, SVM à noyau, K-Means sur des variables d'unités différentes, régression logistique régularisée quand les colonnes n'ont pas la même échelle. Les arbres, les forêts et le Naive Bayes multinomial n'en ont pas besoin. Ici les colonnes TF-IDF sont déjà comparables, et la matrice de thèmes est normalisée avant le K-Means.
  4. Le bagging entraîne des modèles sur des échantillons bootstrap et moyenne leurs votes (forêt aléatoire) : il réduit la variance, et les arbres peuvent tourner en parallèle. Le boosting enchaîne les modèles, chacun corrigé sur l'erreur du précédent (gradient boosting) : il réduit le biais, et l'ordre compte.
  5. Un segment à 62 % d'avis positifs, comme la musique, ne prouve pas que le thème cause la satisfaction. Les produits, la période et la façon d'écrire diffèrent. Le taux décrit le groupe et aide à router les avis. Il ne dit pas ce qui se passerait si l'on changeait le thème.
 
## J3 :
- Activité 3.1 : Wael
- Activité 3.2  : Paul
- Activité 3.3 : Paul
- Activité 3.4 : Wael
- Activité 3.5 : Wael + Paul
- Activité 3.6 : Wael
- Questions de recul :
  1. Choisir le seuil ou les hyperparamètres sur le test, c'est utiliser le test pour décider. Le chiffre final mesure alors cet échantillon-là, pas une performance future. Le test s'ouvre une fois, après que le modèle et le seuil sont fixés.
  2. Le SVM et la logistique ne sont pas significativement différents : 0,003 d'écart, pour un écart-type de plis du même ordre. Le Naive Bayes est en retrait d'environ 0,02, soit plusieurs écarts-types. On s'appuie sur la moyenne et l'écart-type de la validation croisée, pas sur un seul découpage.
  3. Problème binaire : une sortie, activation sigmoïde, perte d'entropie croisée binaire. La sigmoïde donne une probabilité entre 0 et 1. Une sortie softmax à deux neurones dirait la même chose, avec un paramètre de trop.
  4. L'EarlyStopping arrête l'entraînement quand la perte de validation ne s'améliore plus pendant `patience` epochs, et `restore_best_weights` remet les poids de la meilleure epoch. Il coupe les epochs inutiles et limite le surapprentissage.
  5. Un MLP plutôt qu'un modèle linéaire, quand le signal est dans l'ordre des mots ou dans des interactions que des bigrammes ne portent pas, et quand on a assez de données pour le régulariser. Ici ce n'est pas le cas : le réseau fait moins bien, coûte plus de réglages, et ne se lit pas. On le garderait comme expérience, pas comme modèle servi.
 
## J4 :
- Activité 4.1 : Paul
- Activité 4.2 : Paul
- Activité 4.3 : Wael + Paul
- Activité 4.4 : Wael + Paul
- Activité 4.5 : Paul
- Activité 4.6 : Wael
- Questions de recul :
  1. Sérialiser le pipeline complet, et pas seulement la logistique, garantit que le nettoyage et le vocabulaire TF-IDF de l'entraînement sont ceux de la prédiction. Le modèle seul exigerait que l'API reconstitue la matrice à l'identique.
  2. Un 422 signifie que la requête ne respecte pas le contrat (type, borne, champ inconnu) : Pydantic la refuse avant le modèle. Un 400 signifie que la requête est valide au sens du contrat, mais qu'une règle métier la refuse, ici un texte qui ne contient plus aucun mot.
  3. L'interface n'utilise pas `joblib.load` pour n'avoir qu'un seul endroit où le modèle est chargé, versionné et testé. Le jour où le modèle change, l'écran ne change pas.
  4. Data drift : la production reçoit des avis en français, ou presque seulement des avis très courts d'électronique. Les mots du TF-IDF ne sont plus ceux de l'entraînement, alors que la définition des étoiles n'a pas changé. Model drift : l'argot évolue (« sick » devient un compliment) et, à textes comparables, l'accuracy sur une semaine nouvellement étiquetée baisse.
  5. La part d'avis ambigus, la part de textes de moins de quatre mots, la moyenne des probabilités, le taux d'erreurs HTTP et, dès qu'un échantillon est étiqueté, l'accuracy comparée à l'intervalle du test [0,895 ; 0,910].
