# Contexte du projet NLP — CUAD

**Document de reprise pour le groupe**  
**État au 28 novembre 2026**

## Résumé rapide

Le projet porte sur le **repérage automatique de clauses importantes dans des contrats commerciaux anglophones**, à partir du jeu de données CUAD. Le système doit proposer des passages et leurs catégories, sans évaluer le risque juridique ni donner un avis légal.

Le dépôt privé est : <https://github.com/thibaultcavillonelflaco27/projet-nlp-clauses-contrats>.

Le corpus a été téléchargé et exploré localement. Un pipeline reproductible découpe les contrats en fenêtres de texte, conserve les offsets vers les contrats d’origine et prépare des exemples multi-étiquettes. Un premier SVM TF-IDF a maintenant été entraîné et évalué sur la validation au niveau des fenêtres. **Le test officiel n’a pas été évalué et l’approche Transformer reste à implémenter**.

## Sujet et objectifs convenus

- Langue et domaine : contrats commerciaux en anglais.
- Données : CUAD, en conservant initialement ses 41 catégories.
- Entrée visée : contrat complet.
- Sortie visée : un ou plusieurs passages candidats, associés à une ou plusieurs catégories de clauses.
- Limite fonctionnelle : le système localise les clauses ; il ne décide pas si elles sont risquées, valides ou juridiquement importantes dans un cas particulier.
- Comparaison prévue :
  1. une référence classique TF-IDF avec classifieurs SVM linéaires, qui étiquettent des fenêtres candidates ;
  2. une approche Transformer fondée sur LegalBERT et l’extraction de passages, à préciser et implémenter.
- Évaluation prévue : précision, rappel et F1 par catégorie et au niveau des passages, avec une mesure stricte des bornes et une mesure tenant compte du recouvrement. Les erreurs et les catégories rares devront être analysées.

## Corpus et constats observés

CUAD contient 510 contrats et 41 catégories. L’exploration a relevé :

- 20 910 paires contrat-catégorie ;
- 13 823 passages de réponse annotés, dont 2 605 paires contrat-catégorie ont plusieurs passages ;
- de 27 à 777 passages annotés selon la catégorie, donc une forte inégalité de support ;
- un seul très long contexte par contrat, plutôt que des paragraphes déjà découpés ;
- contrats de 109 à 47 733 mots (médiane d’environ 5 006 mots) ;
- annotations de 40 tokens en médiane avec le tokenizer LegalBERT, mais quelques passages sont beaucoup plus longs.

Les fichiers bruts CUAD **ne sont pas dans Git**. Ils sont ignorés par `.gitignore`, dans `data/raw/cuad/`. Les fichiers dérivés qui contiennent les textes des contrats le sont aussi, dans `data/processed/`. Un camarade ayant accès au dépôt devra télécharger ou recevoir CUAD séparément pour exécuter les notebooks.

Sources du jeu de données :

- CUAD : <https://www.atticusprojectai.org/cuad/>
- Dépôt des données : <https://github.com/The-Atticus-Project/cuad>
- Fiche des formats : <https://huggingface.co/datasets/theatticusproject/cuad>

## Découpage en fenêtres

Comme chaque contrat est un seul grand contexte, le projet utilise le tokenizer rapide `nlpaueb/legal-bert-base-uncased` pour créer des fenêtres alignées sur ses tokens, tout en conservant les offsets de caractères d’origine.

Réglage initial retenu : **400 tokens de contexte, avec 200 tokens de chevauchement**. La longueur maximale observée d’une question CUAD est 99 tokens ; avec les trois tokens spéciaux d’une paire BERT, cela donne au plus 502 tokens, sous la limite de 512 de la configuration LegalBERT.

Résultats mesurés :

- 26 903 fenêtres produites, environ 52,8 par contrat ;
- 13 685 réponses sur 13 823 (99,0 %) entièrement contenues dans une même fenêtre ;
- 138 réponses ne tiennent pas entièrement dans une fenêtre ; 39 réponses dépassent 400 tokens.

Les réponses non couvertes doivent rester signalées dans l’évaluation. Il ne faut pas les supprimer silencieusement.

## Exemples préparés pour TF-IDF + SVM

Une fenêtre est positive pour une catégorie dès qu’elle recoupe au moins un passage CUAD étiqueté avec cette catégorie. Les fenêtres peuvent donc avoir plusieurs étiquettes. Un passage qui chevauche une frontière peut rendre positives deux fenêtres voisines ; le classifieur produit des candidats, pas des bornes exactes. Il faudra regrouper ou traiter les candidats voisins lors de l’inférence et de l’évaluation.

La partition train officielle de CUAD (408 contrats) a été divisée au niveau contrat, avec graine 42 :

| Partition | Contrats | Fenêtres | Fenêtres positives (au moins une catégorie) | Fenêtres négatives |
|---|---:|---:|---:|---:|
| Entraînement | 346 | 18 746 | 7 781 | 10 965 |
| Validation | 62 | 3 395 | 1 337 | 2 058 |
| Test officiel | 102 | 4 762 | 2 066 | 2 696 |
| **Total** | **510** | **26 903** | **11 184** | **15 719** |

Les contrats sont disjoints entre les trois partitions. Les 41 catégories sont présentes en train et en validation. **Price Restrictions n’a aucun exemple positif dans le test officiel** ; une métrique test par classe ne sera donc pas calculable pour cette catégorie sur cette partition.

Le notebook de préparation produit localement `data/processed/tfidf_windows.jsonl.gz`, qui contient le texte des fenêtres et leurs étiquettes. Le contenu n’est pas versionné. Il prépare aussi les matrices de labels `y_train`, `y_validation` et `y_test` de taille 41 colonnes, prêtes pour des classifieurs one-vs-rest.

## Première référence SVM (validation seulement)

Le notebook `notebooks/05_entrainement_svm.ipynb` entraîne un `OneVsRestClassifier(LinearSVC(C=1, class_weight="balanced"))`. Il ajuste 41 classifieurs binaires sur le train puis règle un seul seuil global sur validation, en choisissant le seuil de F1 macro maximal parmi −1,0 à +1,0 par pas de 0,1.

| Seuil | Précision micro | Rappel micro | F1 micro | F1 macro |
|---:|---:|---:|---:|---:|
| 0,0 (par défaut) | 0,769 | 0,526 | 0,624 | 0,497 |
| −0,3 (réglé validation) | 0,610 | 0,657 | 0,633 | 0,550 |

Ces chiffres sont **au niveau fenêtre** et ne mesurent pas les bornes exactes des clauses. Les fenêtres voisines n’ont pas encore été fusionnées avant évaluation. Des catégories rares ont des résultats faibles ; par exemple, `Most Favored Nation` ne compte que 2 fenêtres positives en validation. Le modèle, les scores et les prédictions restent localement dans `data/processed/`, exclus de Git. Le test officiel n’a pas été chargé par ce notebook.

## Réglages SVM comparés (validation seulement)

Le notebook `notebooks/06_comparaison_svm_validation.ipynb` conserve le vocabulaire TF-IDF et compare `C=0.1`, `C=1` et `C=3`, avec ou sans pondération équilibrée. Pour chaque variante, il choisit le seuil global ayant le meilleur F1 macro sur validation.

| Réglage | Seuil validation | F1 macro fenêtres | F1 micro fenêtres |
|---|---:|---:|---:|
| `C=1`, sans pondération | −0,5 | 0,557 | 0,640 |
| `C=3`, équilibré | −0,4 | 0,555 | 0,631 |
| `C=1`, équilibré | −0,3 | 0,550 | 0,633 |
| `C=0.1`, équilibré | −0,1 | 0,519 | 0,598 |

`C=1` sans pondération est la meilleure configuration testée, mais l’écart avec la référence est faible. On la retient provisoirement ; tous ces résultats mesurent encore la classification des fenêtres et le test officiel n’a pas été utilisé.

## Évaluation SVM au niveau des passages

Le notebook `notebooks/07_evaluation_passages_svm.ipynb` applique le meilleur réglage SVM trouvé (C=1 sans pondération, seuil score −0,5), puis compare plusieurs seuils et règles de suppression de fenêtres redondantes sur validation seulement. Il calcule des métriques sur l’union des intervalles de caractères prédits et annotés, un rappel de passage quand au moins 50 % de l’annotation est couverte, et un F1 strict qui exige les mêmes bornes.

| Réglage retenu sur validation | F1 caractères macro | F1 caractères micro | Passages couverts à ≥50 % | F1 bornes exactes |
|---|---:|---:|---:|---:|
| Seuil SVM 0,0, suppression des fenêtres ayant un chevauchement relatif ≥0,3 | 0,242 | 0,269 | 44,9 % | 0,000 |

Le F1 strict nul est attendu avec un classifieur qui retourne des fenêtres de 400 tokens plutôt que les bornes fines des clauses. La suppression des fenêtres chevauchantes est une heuristique réglée sur validation ; elle peut aussi écarter deux clauses proches de même catégorie. La faible précision de localisation confirme l’intérêt de l’approche Transformer prévue. Le test officiel n’a pas été utilisé.

## Préparation de l’approche LegalBERT question-réponse

Le notebook `notebooks/08_preparation_legalbert_qa.ipynb` crée un exemple par réponse pouvant tenir dans une fenêtre et au plus un négatif sans réponse par question de contrat. Les exemples issus du test officiel ne sont pas générés.

| Partition | Contrats | Exemples question-réponse | Avec réponse | Sans réponse | Réponses exclues car non contenues |
|---|---:|---:|---:|---:|---:|
| Train | 346 | 23 595 | 9 438 | 14 157 | 83 |
| Validation | 62 | 4 167 | 1 633 | 2 534 | 26 |

Les fichiers `.jsonl.gz` de train et validation (environ 8,9 Mo au total) contiennent les textes et restent localement dans `data/processed/`. Les réponses multiples d’une même catégorie peuvent partager une même paire question-fenêtre avec des cibles différentes ; l’inférence devra chercher plusieurs réponses candidates pour traiter ce cas. Le test est resté exclu.

Le notebook `notebooks/09_finetuning_legalbert.ipynb` est prêt pour le fine-tuning sur le Mac M2 (PyTorch MPS) ou sur un GPU Colab (CUDA). Un contrôle local de l’alignement tokenizer couvre les 11 071 réponses positives sans échec ; la paire question-contexte la plus longue observée fait 503 tokens sur une limite de 512. **Le fine-tuning n’a pas encore été exécuté** ; le modèle QA pré-entraîné initialisera sa tête de question-réponse avant l’apprentissage sur CUAD.

## Contenu du dépôt

- `README.md` : sujet, choix initiaux et constats.
- `requirements.txt` : dépendances Python prévues pour le projet.
- `notebooks/01_exploration_CUAD.ipynb` : exploration du corpus et graphiques.
- `notebooks/02_decoupage_fenetres.ipynb` : contrôle de longueur et couverture des réponses.
- `notebooks/03_preparation_tfidf_svm.ipynb` : production des exemples étiquetés et splits.
- `notebooks/04_vectorisation_tfidf.ipynb` : vocabulaire TF-IDF ajusté sur train et matrices sparse locales.
- `notebooks/05_entrainement_svm.ipynb` : première référence SVM et résultats de validation.
- `notebooks/06_comparaison_svm_validation.ipynb` : comparaison de C et de pondération sur validation.
- `notebooks/07_evaluation_passages_svm.ipynb` : recouvrement des prédictions de fenêtres avec les annotations CUAD sur validation.
- `notebooks/08_preparation_legalbert_qa.ipynb` : préparation des exemples question-réponse, sans test.
- `notebooks/09_finetuning_legalbert.ipynb` : notebook de fine-tuning prévu pour Mac MPS ou Colab CUDA.
- `src/windowing.py` : découpage avec offsets d’origine.
- `src/examples.py` : étiquetage des fenêtres par recouvrement avec les annotations.
- `src/postprocess.py` : suppression de fenêtres très chevauchantes et opérations sur intervalles.
- `src/qa_examples.py` : création des exemples positifs et négatifs pour le Transformer.
- `results/` : tableaux récapitulatifs et figures suivis par Git.
- `data/raw/cuad/` et `data/processed/` : données locales ignorées par Git.

Les notebooks ont été exécutés ici. Le notebook 03 a généré 26 903 exemples ; le texte traité est local. Le dépôt est sur la branche `main`, synchronisée avec `origin/main` au dernier commit.

## Reproduire la préparation

Depuis la racine du dépôt, après avoir placé les fichiers CUAD attendus dans `data/raw/cuad/` :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --prefix "$PWD/.venv" --name cuad_local --display-name "Python (CUAD projet)"
jupyter notebook
```

Ouvrir les notebooks dans l’ordre 01, 02, 03, 04, puis 05. Le tokenizer LegalBERT doit pouvoir être téléchargé depuis Hugging Face au premier lancement, à moins qu’il soit déjà en cache.

## État d’avancement

**Estimation globale : environ 45–50 % du projet.** C’est une estimation par jalons, pas une note : le sujet, les données, l’exploration, la préparation des exemples et une première référence SVM sont faits. Le SVM a une évaluation au niveau des caractères sur validation, et les exemples ainsi que le notebook de fine-tuning LegalBERT sont préparés. Il reste à exécuter le fine-tuning sur Colab, comparer les approches, évaluer le test tenu à l’écart, puis rédiger le rapport.

| Partie attendue | État | Commentaire |
|---|---|---|
| Choisir le thème et la tâche | Fait | Sujet, corpus et sortie cible définis. |
| Préparer les données | Bien avancé | Exploration, fenêtrage, étiquettes et splits préparés. |
| Première approche NLP | Référence et validation passage faites | SVM TF-IDF et réglages comparés ; recouvrement caractère et rappel de passage calculés sur validation. |
| Deuxième approche différente | Données et notebook prêts | Exemples QA train/validation préparés ; fine-tuning sur GPU Colab et évaluation encore à faire. |
| Comparer et évaluer | À faire | Calculer les métriques et analyser les erreurs sans utiliser le test pour les choix de modèle. |
| Rapport final | À faire | Décrire données, méthodes, expériences, résultats, limites et répartition du travail. |

### Prochaines étapes recommandées

1. Lancer le notebook LegalBERT dans Colab sur GPU en y téléversant les fichiers QA train/validation locaux.
2. Implémenter le décodage de plusieurs réponses, régler le seuil sans-réponse sur validation et comparer avec le SVM sur les mêmes métriques de recouvrement.
3. Exécuter une seule évaluation finale sur le test tenu à l’écart.
4. Rédiger le rapport et ajouter les figures et tableaux finaux au dépôt.
