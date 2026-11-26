# Repérage automatique de clauses dans des contrats

## Sujet

Repérer et étiqueter automatiquement les passages correspondant à des catégories de clauses dans des contrats commerciaux anglophones.

## Problématique

Dans quelle mesure une méthode classique de classification et un modèle Transformer peuvent-ils retrouver les passages pertinents et leur catégorie dans un contrat commercial ?

Dans ce projet, une « clause importante » désigne l’une des catégories définies par le jeu de données CUAD. Le système aide à localiser ces clauses ; il n’évalue pas leur risque ni leur validité juridique.

## Corpus prévu

CUAD (Contract Understanding Atticus Dataset) : 510 contrats commerciaux anglophones, annotés sur 41 catégories de clauses. Les catégories seront toutes prises comme périmètre initial. Leur fréquence et leur déséquilibre seront examinés avant l’entraînement.

Sources :

- [Page du jeu de données CUAD](https://www.atticusprojectai.org/cuad/)
- [Fiche et formats du corpus](https://huggingface.co/datasets/theatticusproject/cuad)
- [Dépôt officiel CUAD](https://github.com/The-Atticus-Project/cuad)
- [Article CUAD (NeurIPS 2021)](https://arxiv.org/abs/2103.06268)
- [LegalBERT](https://arxiv.org/abs/2010.02559)

## Entrée et sortie visées

- Entrée : le texte d’un contrat entier.
- Sortie : un ou plusieurs passages repérés, chacun associé à une ou plusieurs catégories.
- Les deux méthodes peuvent produire des délimitations de précision différente ; l’évaluation mesurera leur recouvrement avec les passages annotés.

## Méthodes à comparer

1. **Référence classique** : découper chaque contrat en paragraphes, représenter ceux-ci avec TF-IDF, puis utiliser des SVM linéaires en stratégie un-contre-tous pour prédire zéro, une ou plusieurs catégories. La sortie est le paragraphe candidat et ses étiquettes.
2. **Approche Transformer** : adapter un modèle LegalBERT à l’extraction de réponses. Pour chaque paragraphe et catégorie, le modèle prédit le passage correspondant, ou aucun passage si la catégorie est absente. La sortie est ainsi délimitée plus finement.

Cette comparaison respecte les annotations CUAD, organisées par paragraphe et par catégorie avec les passages de réponse. Il faudra vérifier comment les passages multiples et les paragraphes dépassant la longueur maximale du modèle sont représentés, puis adapter le découpage en conservant les offsets.

## Préparation et évaluation prévues

1. Inspecter le schéma des données, les catégories, le nombre d’annotations par catégorie, la longueur des contrats et des passages.
2. Nettoyer les espaces et sauts de ligne en préservant les offsets, la ponctuation, les numéros de section et les négations.
3. Utiliser le split d’entraînement/test de CUAD, séparé par contrat, et prélever une validation uniquement dans l’entraînement. Ainsi, aucun contrat de test ne participe à l’ajustement des modèles ou des seuils.
4. Comparer précision, rappel et F1 au niveau des tokens/passages et des catégories. Rapporter aussi l’accord exact des bornes comme mesure stricte, puis analyser les erreurs par classe.
5. Rapporter les résultats par catégorie et les limites dues aux classes rares, aux contrats longs et au domaine anglophone.

## Environnement prévu

Python, Jupyter/Google Colab, scikit-learn et Hugging Face Transformers. Colab est disponible pour l’entraînement du Transformer ; le Mac M2 peut servir au prétraitement et aux essais plus légers.

## Structure de travail envisagée

- `notebooks/` : exploration, préparation, expériences et évaluation.
- `src/` : fonctions réutilisables de chargement, prétraitement et métriques.
- `data/` : données locales ignorées par Git si un dépôt est créé.
- `report/` : rapport final.

