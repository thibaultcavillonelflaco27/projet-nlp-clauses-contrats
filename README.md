# Repérage automatique de clauses dans des contrats

## Sujet et objectif

Repérer et étiqueter automatiquement les passages correspondant à des catégories de clauses dans des contrats commerciaux anglophones.

La clause importante est définie ici comme l’une des 41 catégories présentes dans CUAD. Le système sert à localiser ces clauses pour faciliter la revue d’un contrat ; il ne juge pas leur risque ni leur validité juridique.

## Problématique

Dans quelle mesure une méthode classique de classification et un modèle Transformer peuvent-ils retrouver les passages pertinents et leur catégorie dans un contrat commercial ?

## Données

CUAD (Contract Understanding Atticus Dataset) contient 510 contrats commerciaux anglophones et plus de 13 000 annotations réparties sur 41 catégories. Le corpus fournit les contrats en texte ainsi que des passages annotés par paragraphe et catégorie. Les 41 catégories sont le périmètre initial ; leurs fréquences seront examinées avant l’entraînement.

Sources :
- Page CUAD : https://www.atticusprojectai.org/cuad/
- Fiche et formats : https://huggingface.co/datasets/theatticusproject/cuad
- Dépôt officiel : https://github.com/The-Atticus-Project/cuad
- Article CUAD, NeurIPS 2021 : https://arxiv.org/abs/2103.06268
- Article LegalBERT : https://arxiv.org/abs/2010.02559

## Entrée et sortie

- Entrée : texte complet d’un contrat.
- Sortie : un ou plusieurs passages repérés, chacun associé à une ou plusieurs catégories.
- La méthode classique peut renvoyer un paragraphe candidat ; le Transformer vise une délimitation plus fine. L’évaluation mesurera le recouvrement avec les passages annotés.

## Méthodes à comparer

1. Référence classique : découper chaque contrat en paragraphes, représenter les paragraphes avec TF-IDF, puis utiliser des SVM linéaires en stratégie un-contre-tous pour prédire zéro, une ou plusieurs catégories.
2. Approche Transformer : adapter LegalBERT à l’extraction de réponses. Pour chaque paragraphe et catégorie, le modèle prédit le passage correspondant, ou aucun passage si la catégorie est absente.

Les passages multiples et les paragraphes trop longs pour la fenêtre du modèle seront pris en compte à l’inspection du corpus. Les offsets devront être conservés pendant le nettoyage et le découpage.

## Préparation et évaluation

1. Inspecter le schéma, les catégories, leur fréquence, les longueurs des contrats et des passages, ainsi que les paragraphes sans réponse annotée.
2. Nettoyer les espaces et sauts de ligne en préservant les offsets, la ponctuation, les numéros de section et les négations.
3. Utiliser les partitions CUAD séparées par contrat ; prélever la validation uniquement dans l’entraînement afin de garder le test hors de l’ajustement des modèles.
4. Comparer précision, rappel et F1 au niveau des passages et des catégories, rapporter l’accord exact des bornes comme mesure stricte, puis analyser les erreurs par classe.
5. Rapporter les limites dues aux classes rares, aux contrats longs et au domaine anglophone.

## Environnement

Python, Jupyter ou Google Colab, scikit-learn et Hugging Face Transformers. Google Colab est disponible pour l’entraînement du Transformer ; le Mac M2 peut servir au prétraitement et aux essais plus légers.

## Organisation prévue

- notebooks/ : exploration, préparation, expériences et évaluation.
- src/ : chargement, prétraitement et métriques réutilisables.
- data/ : données locales, à exclure du dépôt Git.
- report/ : rapport final.
