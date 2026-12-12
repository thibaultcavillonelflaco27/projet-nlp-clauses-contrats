# Repérage automatique de clauses dans des contrats

## Sujet et objectif

Repérer et étiqueter automatiquement les passages correspondant à des catégories de clauses dans des contrats commerciaux anglophones.

La clause importante est définie ici comme l’une des 41 catégories présentes dans CUAD. Le système sert à localiser ces clauses pour faciliter la revue d’un contrat ; il ne juge pas leur risque ni leur validité juridique.

## Problématique

Dans quelle mesure un classifieur classique, un Transformer extractif et un système RAG peuvent-ils retrouver et justifier les passages pertinents dans un contrat commercial ?

## Données

CUAD (Contract Understanding Atticus Dataset) contient 510 contrats commerciaux anglophones et 41 catégories. L’archive officielle a été téléchargée dans `data/raw/cuad/` ; elle fournit `CUADv1.json`, `train_separate_questions.json` et `test.json`.

L’exploration initiale de `CUADv1.json` donne 20 910 paires contrat-catégorie et 13 823 passages annotés. Parmi ces paires, 2 605 ont plusieurs passages réponse. Le nombre de passages annotés va de 27 à 777 selon la catégorie, donc les classes sont déséquilibrées. On conserve les 41 catégories comme périmètre initial et on analysera les classes rares séparément. Les partitions fournies contiennent 408 contrats d’entraînement et 102 contrats de test.

Chaque contrat est représenté par un seul grand contexte, de 645 à 338 211 caractères (109 à 47 733 mots dans les données inspectées). Les passages annotés font en moyenne 41 mots ; le plus long en fait 479. Il faudra segmenter les contrats en fenêtres chevauchantes avant d’entraîner les modèles, puis vérifier au tokenizer que chaque passage réponse peut être couvert par une fenêtre.

Sources :
- Page CUAD : https://www.atticusprojectai.org/cuad/
- Fiche et formats : https://huggingface.co/datasets/theatticusproject/cuad
- Dépôt officiel : https://github.com/The-Atticus-Project/cuad
- Article CUAD, NeurIPS 2021 : https://arxiv.org/abs/2103.06268
- Article LegalBERT : https://arxiv.org/abs/2010.02559

## Résultats de l’exploration initiale

Le notebook [`01_exploration_CUAD.ipynb`](notebooks/01_exploration_CUAD.ipynb) a été exécuté sur les données locales. Il valide les offsets des réponses annotées et confirme que les partitions CUAD ne partagent aucun contrat. Les contextes contiennent de 109 à 47 733 mots (médiane : 5 006), ce qui confirme la nécessité d’un découpage en fenêtres avant la modélisation.

Les fréquences par catégorie et les longueurs des contrats sont visualisées ci-dessous ; les images sont enregistrées dans `results/figures/`.

![Passages annotés par catégorie](results/figures/cuad_annotations_par_categorie.png)

![Distribution de la longueur des contrats](results/figures/cuad_longueur_contrats.png)

## Découpage en fenêtres

Le notebook [`02_decoupage_fenetres.ipynb`](notebooks/02_decoupage_fenetres.ipynb) et le module [`src/windowing.py`](src/windowing.py) découpent les contrats avec le tokenizer rapide LegalBERT, tout en conservant les offsets de caractères d’origine. Le premier réglage testé est **400 tokens par fenêtre avec 200 tokens de chevauchement**. La plus longue question CUAD compte 99 tokens ; avec les trois tokens spéciaux d’une paire BERT, une entrée question-contexte reste donc à 502 tokens, sous la limite de 512 configurée pour [LegalBERT](https://huggingface.co/nlpaueb/legal-bert-base-uncased/blob/main/config.json).

Sur les 13 823 passages annotés, 13 685 (99,0 %) sont intégralement contenus dans au moins une fenêtre. Les 138 passages restants, dont 39 dépassent 400 tokens, sont conservés dans l’analyse des limites. Le découpage produit 26 903 fenêtres (52,8 par contrat en moyenne). Les couvertures par catégorie sont dans `results/coverage_fenetres_par_categorie.csv`, avec deux graphiques dans `results/figures/`.

Pour reproduire localement, activer l’environnement du dépôt, installer `requirements.txt`, puis enregistrer un noyau Jupyter dédié avant d’ouvrir le notebook :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --prefix "$PWD/.venv" --name cuad_local --display-name "Python (CUAD projet)"
jupyter notebook
```

## Exemples TF-IDF + SVM

Le notebook [`03_preparation_tfidf_svm.ipynb`](notebooks/03_preparation_tfidf_svm.ipynb) et [`src/examples.py`](src/examples.py) associent les fenêtres aux 41 catégories CUAD. Une fenêtre est positive pour une catégorie dès qu’elle recoupe un passage annoté ; une fenêtre peut avoir plusieurs étiquettes. Les exemples textuels dérivés sont enregistrés localement dans `data/processed/tfidf_windows.jsonl.gz`, et ne sont pas envoyés sur GitHub.

La partition CUAD d’entraînement a été séparée par contrat en **346 contrats pour l’entraînement et 62 pour la validation** ; les **102 contrats de test** officiels restent isolés. Cela donne 18 746 fenêtres d’entraînement, 3 395 de validation et 4 762 de test. Les 41 catégories sont présentes en train et en validation ; **Price Restrictions n’a aucun exemple positif dans le test officiel**, donc sa performance test ne pourra pas être mesurée sur ce split. Les tableaux récapitulatifs sont dans `results/tfidf_examples_splits.csv` et `results/tfidf_examples_par_categorie.csv`.

## Vectorisation TF-IDF

Le notebook [`04_vectorisation_tfidf.ipynb`](notebooks/04_vectorisation_tfidf.ipynb) applique une première configuration TF-IDF (unigrammes et bigrammes, vocabulaire plafonné à 100 000 termes). Le vectoriseur est ajusté uniquement sur les fenêtres d’entraînement ; validation et test sont transformés avec ce vocabulaire. Les matrices creuses contiennent 18 746 lignes train, 3 395 validation et 4 762 test, chacune avec 100 000 caractéristiques. La densité de la matrice train est de 0,313 %.

Les matrices TF-IDF, matrices d’étiquettes et vocabulaire sauvegardés restent dans `data/processed/` et sont exclus de Git. Les statistiques suivies par Git sont dans `results/tfidf_vectorization_summary.csv`. Cette configuration sert de représentation initiale ; la première référence SVM est décrite dans la section suivante.

## Premier modèle SVM — validation

Le notebook [`05_entrainement_svm.ipynb`](notebooks/05_entrainement_svm.ipynb) entraîne un classifieur one-vs-rest composé de 41 `LinearSVC` (`C=1`, `class_weight="balanced"`). Sur la validation, au niveau des fenêtres, le F1 macro est de **0,497** au seuil par défaut 0 et de **0,550** avec le seuil global −0,30 choisi pour maximiser le F1 macro de validation. Au seuil réglé, le F1 micro est **0,633** (précision 0,610 ; rappel 0,657). Ces résultats ne sont pas des scores de localisation exacte des clauses : la fusion des fenêtres voisines et l’évaluation au niveau des passages restent à faire. Le test officiel n’a pas été utilisé pour ces choix.

Les métriques globales sont dans `results/svm_validation_global_metrics.csv`, les résultats par catégorie dans `results/svm_validation_par_categorie.csv` et leur graphique dans `results/figures/svm_validation_f1_par_categorie.png`. Le modèle et les scores de validation sont dans `data/processed/`, en local et exclus de Git. Il s’agit d’une première référence, pas encore d’une comparaison optimisée.

## Comparaison de réglages SVM sur validation

Le notebook [`06_comparaison_svm_validation.ipynb`](notebooks/06_comparaison_svm_validation.ipynb) compare trois variantes à la référence (`C=1` équilibré), avec le même TF-IDF. Les seuils sont réglés sur validation par F1 macro ; le test officiel n’est pas utilisé.

| Réglage | Seuil retenu | F1 macro fenêtres | F1 micro fenêtres |
|---|---:|---:|---:|
| `C=1`, sans pondération | −0,5 | 0,557 | 0,640 |
| `C=3`, pondération équilibrée | −0,4 | 0,555 | 0,631 |
| `C=1`, pondération équilibrée (référence) | −0,3 | 0,550 | 0,633 |
| `C=0,1`, pondération équilibrée | −0,1 | 0,519 | 0,598 |

La configuration sans pondération est la meilleure de ce petit balayage, de peu. Elle est conservée comme choix provisoire pour la suite ; les mesures restent au niveau fenêtre. Le tableau complet se trouve dans `results/svm_validation_comparaison_reglages.csv` et le graphique dans `results/figures/svm_comparaison_reglages_validation.png`.

## Évaluation du recouvrement des clauses par le SVM

Le notebook [`07_evaluation_passages_svm.ipynb`](notebooks/07_evaluation_passages_svm.ipynb) mesure le recouvrement des fenêtres candidates avec les passages CUAD sur validation. Il compare les fenêtres positives brutes à une suppression des doublons par chevauchement, puis calcule des métriques au niveau des caractères. Le meilleur réglage validation testé donne un F1 caractères macro de **0,242**, un F1 caractères micro de **0,269** et couvre au moins 50 % de **44,9 %** des passages annotés. Le F1 strict à bornes identiques est **0** : le SVM retourne des fenêtres trop larges pour localiser précisément les clauses. Ce résultat motive l’approche Transformer d’extraction de passages. Le test officiel reste intact.

Les comparaisons sont dans `results/svm_validation_recouvrement_passages.csv`, les résultats par catégorie dans `results/svm_validation_recouvrement_par_categorie.csv` et le code de post-traitement dans `src/postprocess.py`.

## LegalBERT et comparaison sur validation

Le notebook [`09_finetuning_legalbert.ipynb`](notebooks/09_finetuning_legalbert.ipynb) a été exécuté dans Colab sur un GPU Tesla T4 pendant deux époques (23 521 exemples train, 4 152 validation). La validation loss est passée de 0,643 à 0,580. Le modèle a été sauvegardé dans Google Drive ; aucun poids n’est versionné dans Git.

Le notebook [`10_evaluation_legalbert.ipynb`](notebooks/10_evaluation_legalbert.ipynb) évalue toutes les fenêtres des 62 contrats de validation et règle le seuil de réponse impossible ainsi que la NMS sur cette partition. Avec un seuil de 2,953125 et une NMS de 0,45, LegalBERT obtient un F1 caractères macro de **0,360**, un F1 micro de **0,346**, un rappel macro de passages couverts à 50 % de **69,3 %** et un F1 de bornes exactes de **0,280**. Le SVM de référence (seuil 0, NMS 0,3) obtient respectivement **0,242**, **0,269**, **44,9 %** et **0,000**.

LegalBERT produit toutefois 4 042 passages candidats pour 1 659 passages annotés, ce qui signale encore des faux positifs. Ces métriques sont des résultats de validation — le seuil a été choisi dessus — et non une estimation finale indépendante. Le test officiel n’a pas été utilisé. Le tableau est dans `results/comparaison_svm_legalbert_validation.csv`.

## Prototype RAG — validation

Le notebook [`11_rag_cuad.ipynb`](notebooks/11_rag_cuad.ipynb) compare BM25 et MiniLM dense comme retrievers, puis passe le meilleur passage top-1 à FLAN-T5-base pour obtenir une citation. Le dense est choisi selon Recall@5 : **0,439**, contre **0,424** pour BM25. BM25 fait légèrement mieux à Recall@1 (0,216 contre 0,205), et les deux sont proches à Recall@3 (0,348 contre 0,350).

Sur 2 542 questions contrat-catégorie, 1 341 sorties (52,8 %) sont recopiées exactement depuis le passage récupéré. Cette vérification de source ne garantit pas que la citation corresponde à la clause annotée : le F1 caractère macro du RAG est **0,020**, son F1 micro **0,023**, et son rappel macro de passages couverts à 50 % **1,6 %**. Le modèle génératif cite donc souvent du texte présent dans l’évidence mais peu pertinent pour la réponse CUAD. Le protocole ne fournit qu’un passage au générateur et demande une seule réponse par catégorie et contrat, ce qui limite aussi le rappel des catégories multi-clauses.

Ces résultats restent une expérience de méthode sur validation, pas un score indépendant. Le test officiel est intact. Les tableaux sont dans `results/rag_retrieval_recall_validation.csv`, `results/rag_validation_summary.csv` et `results/comparaison_trois_methodes_validation.csv`. Références : [FLAN-T5-base](https://huggingface.co/google/flan-t5-base) et [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

L’analyse qualitative de validation a aussi relevé trois cas SVM : une clause de licence longue manquée, une fenêtre issue d’une table des matières prise pour un nom de document, et une clause de responsabilité couverte à 49,1 % (juste sous le seuil de couverture à 50 %). Les cas et offsets sont répertoriés sans recopier les contrats dans `results/erreurs_representatives_validation_svm.csv`.

## Évaluation finale sur le test

Le SVM a été évalué une fois sur les 102 contrats officiels avec son réglage gelé sur validation (seuil 0, NMS 0,3) : F1 caractères macro **0,264**, micro **0,259**, rappel macro des passages à 50 % **43,8 %**, F1 bornes exactes **0**. Aucun paramètre n’a été choisi sur le test. Le résultat SVM est dans `results/svm_test_summary.csv` et les métriques par catégorie dans `results/svm_test_par_categorie.csv`.

Le notebook [`12_evaluation_finale_test.ipynb`](notebooks/12_evaluation_finale_test.ipynb) applique les réglages gelés de LegalBERT et du RAG aux mêmes contrats test, puis compare les trois approches. Il utilise le modèle LegalBERT déjà sauvegardé dans Drive, l’export local `data/processed/legalbert_test_contracts.jsonl.gz` et le résumé SVM ci-dessus. Ne pas modifier les seuils ou le retriever après inspection des scores test.

## Préparation LegalBERT question-réponse

Le notebook [`08_preparation_legalbert_qa.ipynb`](notebooks/08_preparation_legalbert_qa.ipynb) crée les exemples question-contexte pour LegalBERT avec des fenêtres de 320 tokens et 160 tokens de chevauchement. Ce réglage couvre 98,1 % des passages CUAD ; le SVM conserve ses fenêtres de 400/200. Chaque réponse représentable fournit un exemple positif et chaque question de contrat reçoit au plus un négatif échantillonné. Résultat : 23 521 exemples train (9 350 positifs, 14 171 sans réponse) et 4 152 validation (1 615 positifs, 2 537 sans réponse). Le test est exclu. Les exemples et les 62 contrats complets de validation restent dans `data/processed/`, ignorés par Git, car ils contiennent le texte des contrats.

Le notebook [`09_finetuning_legalbert.ipynb`](notebooks/09_finetuning_legalbert.ipynb) a été exécuté dans Colab sur un GPU Tesla T4 pendant deux époques ; la validation loss est passée de 0,643 à 0,580. Le modèle est sauvegardé dans le Drive du projet et n’est pas versionné dans Git.

## Entrée et sortie

- Entrée : texte complet d’un contrat.
- Sortie : un ou plusieurs passages repérés, chacun associé à une ou plusieurs catégories.
- Les contrats entiers seront segmentés en fenêtres candidates avec leurs offsets d’origine.
- La méthode classique renverra une fenêtre candidate ; le Transformer visera une délimitation plus fine. L’évaluation mesurera le recouvrement avec les passages annotés.

## Méthodes à comparer

1. Référence classique : découper chaque contrat en fenêtres candidates, représenter celles-ci avec TF-IDF, puis utiliser des SVM linéaires en stratégie un-contre-tous pour prédire zéro, une ou plusieurs catégories. La sortie est la fenêtre candidate et ses étiquettes.
2. Approche Transformer : adapter LegalBERT à l’extraction de réponses. Pour chaque fenêtre et catégorie, le modèle prédit le passage correspondant, ou aucun passage si la catégorie est absente. La sortie est ainsi délimitée plus finement.

Cette comparaison respecte les annotations CUAD, organisées par contrat et catégorie avec zéro, un ou plusieurs passages de réponse. Les fenêtres devront conserver les offsets et se chevaucher assez pour couvrir les réponses. Le pas et la taille seront fixés après vérification avec le tokenizer du modèle.

## Préparation et évaluation

1. Inspecter le schéma des données, les catégories, leurs fréquences, les longueurs des contrats et des passages. Cette exploration initiale est faite ; ses statistiques sont consignées ci-dessus.
2. Nettoyer les espaces et sauts de ligne en préservant les offsets, la ponctuation, les numéros de section et les négations.
3. Utiliser les partitions fournies par CUAD, séparées par contrat, et prélever une validation uniquement dans l’entraînement afin de garder le test hors de l’ajustement des modèles.
4. Comparer précision, rappel et F1 au niveau des passages et des catégories, rapporter l’accord exact des bornes comme mesure stricte, puis analyser les erreurs par classe.
5. Rapporter les limites dues aux classes rares, aux contrats longs et au domaine anglophone.

## Environnement

Python, Jupyter ou Google Colab, scikit-learn et Hugging Face Transformers. Google Colab est disponible pour l’entraînement du Transformer ; le Mac M2 peut servir au prétraitement et aux essais plus légers.

## Organisation prévue

- notebooks/ : exploration, préparation, expériences et évaluation.
- src/ : chargement, prétraitement et métriques réutilisables.
- data/ : données locales, à exclure du dépôt Git.
- report/ : rapport final.
