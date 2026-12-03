# 🎬 Prédiction multimodale du taux de clic (MM-CTR) sur MicroLens

**Une solution en cascade pour le challenge WWW 2025 EReL@MIR — Multimodal CTR Prediction**

*Tâche 1 : apprendre un bon vecteur pour chaque vidéo · Tâche 2 : prédire le clic*

[![AUC validation](https://img.shields.io/badge/AUC%20validation-0%2C8029-brightgreen?style=for-the-badge)](#-résultats)
[![AUC test](https://img.shields.io/badge/AUC%20test%20Codabench-0%2C7935-blue?style=for-the-badge)](#-résultats)
[![Baseline](https://img.shields.io/badge/Baseline%20officielle-0%2C7612-lightgrey?style=for-the-badge)](https://github.com/reczoo/WWW2025_MMCTR_Challenge)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FuxiCTR](https://img.shields.io/badge/FuxiCTR-2.3.10-orange)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU%20T4-20BEFF?logo=kaggle&logoColor=white)
![Licence](https://img.shields.io/badge/Licence-Apache%202.0-blue)


---

## 📌 Présentation

Sur une plateforme de micro-vidéos, il faut décider pour chaque utilisateur quelle vidéo afficher. Ce projet prédit la **probabilité qu'un utilisateur clique sur une micro-vidéo** (pCTR) à partir de deux types d'information :

- **ce que l'utilisateur a regardé avant** (son historique) ;
- **le contenu de chaque vidéo** : texte du titre, image de couverture et tags.

Le challenge impose **deux modèles séparés, entraînés l'un après l'autre** (mode cascade) :

| Étape | Question | Sortie |
|---|---|---|
| **Tâche 1 — Embedding des vidéos** | Comment résumer chaque vidéo dans un petit vecteur ? | un vecteur de 128 dimensions par vidéo |
| **Tâche 2 — Prédiction du clic** | Avec cet historique, l'utilisateur va-t-il cliquer sur cette vidéo ? | une probabilité de clic |

### ✨ Points forts

- 📈 **AUC validation 0,8029** avec la version finale (v3), soit **+0,043** par rapport à la baseline officielle DIN (0,7599).
- 🏁 **AUC test Codabench 0,7935** avec la version précédente (v2), contre 0,7612 pour la baseline officielle. Le score test de la v3 est en attente sur Codabench.
- 🧠 **Tâche 1 :** un encodeur multimodal (texte, image, embedding officiel, tags, identifiant) entraîné avec **deux objectifs** : InfoNCE sur les vidéos regardées ensemble, plus une aide au clic retirée après l'entraînement.
- 🎯 **Tâche 2 :** **MMCTRNet**, un modèle écrit pour ce projet : un Transformer sur l'historique, cinq résumés de l'intérêt de l'utilisateur, puis CrossNetV2 ‖ DNN.
- ✅ **Conforme aux règles** : données du challenge seulement, deux modèles entraînés séparément, mêmes variables d'entrée que la baseline.
- ⚙️ Tout tourne sur un **GPU Kaggle T4 gratuit**, en environ 1 h 15.

---

## 📑 Sommaire

1. [Vue d'ensemble : la cascade](#-vue-densemble--la-cascade)
2. [Tâche 1 — Embeddings multimodaux](#-tâche-1--embeddings-multimodaux)
3. [Tâche 2 — Modèle MMCTRNet](#-tâche-2--modèle-mmctrnet)
4. [Résultats](#-résultats)
5. [Hyperparamètres](#%EF%B8%8F-hyperparamètres)
6. [Conformité aux règles du challenge](#-conformité-aux-règles-du-challenge)
7. [Remarque importante sur le jeu de données](#%EF%B8%8F-remarque-importante-sur-le-jeu-de-données)
8. [Comment l'exécuter](#-comment-lexécuter)
9. [Structure du dépôt](#-structure-du-dépôt)
10. [Historique des expériences](#-historique-des-expériences)
11. [Leçons apprises et perspectives](#-leçons-apprises-et-perspectives)
12. [Références, remerciements et licence](#-références-remerciements-et-licence)

---

## 🔗 Vue d'ensemble : la cascade

La Tâche 1 est entraînée en premier et produit un vecteur **figé** pour chacune des 91 718 vidéos. La Tâche 2 est ensuite entraînée avec ces vecteurs, sans jamais les modifier. Le seul lien entre les deux modèles est le fichier `item_info.parquet`.

```mermaid
flowchart LR
    subgraph DATA["Données MicroLens_1M_x2"]
        D1("`**Contenu des vidéos**
        titre · image · tags`")
        D2("`**Historiques**
        vidéos regardées avant`")
        D3("`**Impressions du train**
        utilisateur · vidéo · clic`")
    end
    subgraph T1["Tâche 1 · Modèle d'embedding"]
        E("`**Encodeur multimodal v3**
        InfoNCE + aide au clic`")
    end
    EMB[("`**Embedding 128**
    91 718 vidéos
    figé`")]
    subgraph T2["Tâche 2 · Modèle CTR"]
        C("`**MMCTRNet**
        Transformer
        CrossNetV2 ‖ DNN`")
    end
    OUT("`**pCTR**
    probabilité de clic`")
    SUB("`**Codabench**
    prediction.csv`")
    D1 --> E
    D2 -. "paires co-regardées" .-> E
    D3 -. "clics du train" .-> E
    E --> EMB --> C
    D2 --> C
    D3 --> C
    C --> OUT --> SUB
    classDef model fill:#e8f0ff,stroke:#1f6bff,stroke-width:3px,color:#0a1838
    classDef emb fill:#e6f8f0,stroke:#1fa971,stroke-width:3px,color:#0a1838
    class E,C model
    class EMB emb
```

---

## 🧠 Tâche 1 — Embeddings multimodaux

### L'idée

Chaque vidéo est décrite par **5 sources d'information**. Trois sont déjà calculées dans le dataset, et deux sont apprises pendant l'entraînement. L'encodeur les combine et les compresse en un seul vecteur de 128 dimensions.

```mermaid
flowchart LR
    subgraph IN["5 sources par vidéo"]
        A("`**Texte**
        BERT · 768`")
        B("`**Image**
        CLIP · 1 024`")
        C("`**Embedding officiel**
        128`")
        T("`**Tags**
        jusqu'à 5`")
        I("`**Identifiant**
        de la vidéo`")
    end
    N("`**Centrage + L2**
    par source · 1 920`")
    TE("`**Tags appris**
    64, moyennés`")
    IE("`**ID appris · 64**
    oublié 30 % du temps`")
    CAT("`**Concaténation**
    2 048`")
    MLP("`**Encodeur MLP**
    2 048 → 768 → 128
    LayerNorm · GELU · Dropout`")
    Z[("`**Embedding vidéo**
    128 · figé`")]
    A --> N
    B --> N
    C --> N
    T --> TE
    I --> IE
    N --> CAT
    TE --> CAT
    IE --> CAT
    CAT --> MLP --> Z
    classDef learn fill:#e6f8f0,stroke:#1fa971,stroke-width:2px,color:#0a1838
    classDef model fill:#e8f0ff,stroke:#1f6bff,stroke-width:3px,color:#0a1838
    class TE,IE learn
    class MLP model
    class Z learn
```

**Pourquoi ces choix ?**

| Choix | Raison |
|---|---|
| **Centrage + normalisation L2** de chaque source | BERT, CLIP et l'embedding officiel n'ont pas la même échelle. Sans ce nettoyage, une source pourrait dominer les autres. |
| **Tags appris** | Les tags donnent le thème de la vidéo, utile quand le texte et l'image ne suffisent pas. |
| **Identifiant appris + ID-dropout 30 %** | L'identifiant apporte un signal collaboratif. On l'oublie 30 % du temps pour que le modèle continue à utiliser le contenu, ce qui aide les vidéos rares. |

### Entraînement : deux objectifs

L'encodeur apprend avec deux exercices en même temps, uniquement sur les données du train.

```mermaid
flowchart TB
    ENC("`**ItemEncoderV3**
    vecteur 128 par vidéo`")
    subgraph EX1["Exercice 1 · co-visionnage"]
        P("`**Paires co-regardées**
        fenêtres 1, 2, 3 dans l'historique`")
        L1("`**InfoNCE symétrique**
        τ = 0,07`")
        P --> L1
    end
    subgraph EX2["Exercice 2 · aide au clic"]
        H("`**Impressions du train**
        20 dernières vidéos + vidéo cible`")
        CH("`**ClickHead**
        utilisateur = moyenne de l'historique`")
        L2("`**BCE**
        clic ou non`")
        H --> CH --> L2
    end
    LOSS("`**perte = InfoNCE + 1,0 × BCE**`")
    DROP("`ClickHead retirée
    après l'entraînement`")
    ENC --> P
    ENC --> H
    L1 --> LOSS
    L2 --> LOSS
    LOSS -. "rétro-propagation" .-> ENC
    CH -.-> DROP
    classDef model fill:#e8f0ff,stroke:#1f6bff,stroke-width:3px,color:#0a1838
    classDef drop fill:#fdecec,stroke:#e03131,stroke-width:2px,color:#0a1838
    class ENC model
    class DROP drop
```

- **Exercice 1 — InfoNCE symétrique :** deux vidéos regardées l'une après l'autre par un même utilisateur doivent avoir des vecteurs proches, et des vidéos sans lien doivent être éloignées.
- **Exercice 2 — aide au clic (BCE) :** une petite tête utilisateur apprend à prédire les clics du train à partir des vecteurs. Elle force les vecteurs à contenir l'information utile au clic. **Cette tête est jetée** : seule la sortie de 128 dimensions est gardée.
- **Export :** les vecteurs sont normalisés puis remis à l'échelle de l'embedding officiel. Ils remplacent la colonne `item_emb_d128` dans `item_info.parquet`.

---

## 🎯 Tâche 2 — Modèle MMCTRNet

### Architecture

```mermaid
flowchart LR
    subgraph INPUT["Entrées"]
        HIST("`**Historique**
        64 dernières vidéos`")
        TGT("`**Vidéo cible**
        celle qu'on évalue`")
        CTX("`**Statistiques**
        likes · vues`")
        T1E[("`**Embedding Tâche 1**
        128 · figé
        item_info.parquet`")]
    end
    subgraph EMB["Couche d'embedding"]
        EH("`**Historique**
        64 × 192
        ID ‖ tags ‖ Tâche 1`")
        ET("`**Vidéo cible** · 192
        ID ‖ tags ‖ Tâche 1`")
        ES("`**Statistiques** · 128`")
    end
    subgraph SEQ["Module de séquence"]
        TR("`**Transformer**
        lit SEULEMENT l'historique
        2 couches · 1 tête`")
        LT("`**Long terme**
        moyenne`")
        ST("`**Court terme**
        8 dernières`")
        TA("`**Intérêt ciblé**
        attention de la cible`")
        SIM("`**Similarités**
        cos max · cos moyen`")
    end
    CAT("`**Concaténation**
    898`")
    subgraph INT["Interactions"]
        CR("`**CrossNetV2**
        3 couches`")
        DN("`**DNN**
        1024 → 512 → 256`")
    end
    HEAD("`**MLP 64 · 32**
    + sigmoïde`")
    Y("`**pCTR**`")
    HIST --> EH
    T1E --> EH
    T1E --> ET
    TGT --> ET
    CTX --> ES
    EH --> TR
    TR --> LT
    TR --> ST
    TR --> TA
    ET -. "requête" .-> TA
    EH --> SIM
    ET --> SIM
    ET == "cible directe" ==> CAT
    LT --> CAT
    ST --> CAT
    TA --> CAT
    SIM --> CAT
    ES --> CAT
    CAT --> CR
    CAT --> DN
    CR --> HEAD
    DN --> HEAD
    HEAD --> Y
    classDef model fill:#e8f0ff,stroke:#1f6bff,stroke-width:3px,color:#0a1838
    classDef target fill:#fff3e3,stroke:#f08c00,stroke-width:3px,color:#0a1838
    class TR,CR,DN model
    class TGT,ET target
    classDef emb fill:#e6f8f0,stroke:#1fa971,stroke-width:3px,color:#0a1838
    class T1E emb
```

### Fonctionnement, étape par étape

1. **Couche d'embedding** — pour chaque vidéo (de l'historique et la cible), le modèle va chercher son embedding de la Tâche 1, figé, dans `item_info.parquet`. Chaque vidéo devient un vecteur de 192 : identifiant (64) ‖ tags (64) ‖ embedding de la Tâche 1 projeté de 128 à 64. Les statistiques (likes, vues) donnent un vecteur de 128.
2. **Séparation** — la dernière vidéo de la séquence est la **cible**, les autres forment l'**historique**.
3. **Transformer** — il lit **seulement l'historique** (masque de padding, encodage de position appris). La cible ne passe pas par le Transformer.
4. **Cinq résumés de l'utilisateur** :
   - **long terme** : la moyenne de tout l'historique ;
   - **court terme** : les 8 dernières vidéos ;
   - **intérêt ciblé** : la cible sert de requête dans une attention sur l'historique ;
   - **deux similarités** : le cosinus maximum et le cosinus moyen entre la cible et l'historique, calculés dans l'espace des embeddings de la Tâche 1.
5. **Concaténation** — cible 192 + statistiques 128 + 3 × 192 + 2 = **898**.
6. **Interactions** — **CrossNetV2** (croisements explicites de variables) et un **DNN** fonctionnent en parallèle. Leurs sorties (898 + 256 = 1 154) passent dans un MLP final avec une sigmoïde.

### Stabilité de l'entraînement

| Problème | Solution dans le code |
|---|---|
| Un historique vide peut produire des NaN dans l'attention | masque au format PyTorch (`True` = ignorer) dès la conception, et cas « historique vide » géré |
| Prédictions invalides qui font planter la perte BCE | `nan_to_num` puis clamp sur la prédiction |
| Gradients qui explosent | `clip_grad_norm` (norme max 10), et un batch est ignoré si son gradient n'est pas fini |
| Sur-apprentissage après 2 à 3 époques | évaluation toutes les 750 itérations, meilleur modèle conservé, arrêt anticipé (patience 3) |

---

## 📊 Résultats

Tous les résultats sont obtenus sur le jeu **propre MicroLens_1M_x2**. La métrique officielle est l'**AUC**.

| Version | Embeddings (Tâche 1) | Modèle CTR (Tâche 2) | AUC validation | AUC test Codabench |
|---|---|---|:---:|:---:|
| Baseline officielle | officiels | DIN | 0,7599 | 0,7612 |
| v2 | Tâche 1 v2 (contenu, InfoNCE) | MMCTRNet | 0,7934 | **0,7935** |
| **v3 (finale)** | **Tâche 1 v3** (+ ID, + aide au clic) | **MMCTRNet** | **0,8029** | en attente |

> Logloss de validation de la v3 : 0,4009. La soumission test de la v3 a été envoyée sur Codabench le 01/12/2026, mais elle était encore dans la file d'évaluation au moment de la rédaction. La v2 a un score test presque égal à son score de validation (0,7935 contre 0,7934), ce qui montre que la validation est fiable.

### Progression

```mermaid
flowchart LR
    B("`**Baseline DIN**
    0,7599`") -->|"+0,0335"| V2("`**v2**
    0,7934`")
    V2 -->|"+0,0095"| V3("`**v3 finale**
    0,8029`")
    classDef final fill:#e8f0ff,stroke:#1f6bff,stroke-width:3px,color:#0a1838
    class V3 final
```

**Ce que disent les chiffres**

- **La Tâche 1 apporte la plus grande partie du gain.** De meilleurs embeddings de vidéos améliorent nettement le modèle CTR.
- **La v3 gagne encore +0,0095** grâce à l'identifiant appris (avec ID-dropout) et à l'aide au clic pendant l'entraînement de la Tâche 1.
- **Au total : +0,043 d'AUC** par rapport à la baseline officielle, avec les mêmes variables d'entrée.

---

## ⚙️ Hyperparamètres

Toutes les valeurs sont lues dans le code et dans `config/MMCTR_t1v3`. Aucune n'est estimée.

**Tâche 1 v3 — encodeur**

| Paramètre | Valeur |
|---|---|
| Optimiseur | AdamW (weight decay 1e-4) |
| Learning rate | 1e-3, cosine |
| Batch (paires / impressions) | 4 096 / 2 048 |
| Époques | 3 |
| Température InfoNCE τ | 0,07 |
| Poids de l'aide au clic λ | 1,0 |
| Dimension cachée / sortie | 768 / 128 |
| Tags / ID | 64 / 64 |
| ID-dropout | 30 % |
| Graine | 0 |

**Tâche 2 — MMCTRNet**

| Paramètre | Valeur |
|---|---|
| Optimiseur | Adam |
| Learning rate | 5e-4 |
| Batch | 2 048 |
| Époques max | 4 |
| Taille d'embedding | 64 |
| Dropout | 0,2 |
| Transformer | 2 couches, 1 tête, FF 256, 64 vidéos |
| Court terme | 8 dernières vidéos |
| CrossNetV2 ‖ DNN | 3 couches ‖ [1024, 512, 256] |
| Évaluation | toutes les 750 itérations, patience 3 |
| Graine | 20242025 |

> `max_gradient_norm = 10` et `reduce_lr_on_plateau` ne sont pas écrits dans la configuration : ce sont les valeurs par défaut de FuxiCTR 2.3.10.

---

## ✅ Conformité aux règles du challenge

| Règle | Comment elle est respectée |
|---|---|
| Pas de données externes | seules les données MicroLens_1M_x2 fournies sont utilisées (BERT, CLIP, embedding officiel, tags, interactions du train) |
| Grands modèles open source uniquement | aucun nouveau grand modèle : les embeddings BERT et CLIP sont ceux du dataset |
| Pas d'entraînement de bout en bout CTR + embedding | la Tâche 1 est entraînée **seule**, puis ses vecteurs sont **figés** avant la Tâche 2 |
| Mode cascade : pas de variables supplémentaires | MMCTRNet utilise **les mêmes variables d'entrée** que la baseline officielle |

**Remarque sur l'identifiant de la vidéo.** L'identifiant `item_id` est une variable fournie par le challenge, et l'énoncé de la Tâche 1 parle d'embeddings « combinés avec d'autres variables d'identifiant ». Pour que le vecteur ne dépende pas seulement de l'identifiant, il est oublié 30 % du temps (ID-dropout). La version v2, sans identifiant, atteint déjà 0,7934.

---

## ⚠️ Remarque importante sur le jeu de données

Le challenge utilisait d'abord le découpage **MicroLens_1M_x1**, sur lequel les gagnants de 2025 annonçaient des AUC autour de **0,98**. Les organisateurs ont ensuite annoncé, dans le [dépôt officiel](https://github.com/reczoo/WWW2025_MMCTR_Challenge), que **x1 contient une fuite d'information sur les labels**. Ils ont publié un découpage propre, **MicroLens_1M_x2**, et ouvert la **Research Phase #2**, avec un nouveau format de soumission (colonne `Task1&2`).

Effet de la fuite, mesuré dans ce projet :

| Modèle | x1 (avec fuite) — AUC valid | x2 (propre) — AUC valid |
|---|:---:|:---:|
| Baseline officielle DIN | ≈ 0,87 | 0,760 |
| Transformer–DCNv2 du 1er de 2025 (code original) | ≈ 0,95 | 0,541 |

> **Tous les résultats de ce dépôt sont obtenus sur x2.** Ils ne doivent pas être comparés au classement de 2025.

---

## 🚀 Comment l'exécuter

La solution finale tient dans **un seul notebook** : [`notebooks/04_solution_finale_v3.ipynb`](notebooks/04_solution_finale_v3.ipynb). Il n'a besoin d'aucun fichier d'entrée.

```mermaid
flowchart LR
    S1("`**1 · Setup**
    code officiel + FuxiCTR
    + données x2`") --> S2("`**2 · Tâche 1 v3**
    entraînement ~3 époques
    export 128`")
    S2 --> S3("`**3 · Cascade**
    item_info.parquet
    remplacé`")
    S3 --> S4("`**4 · Tâche 2**
    MMCTRNet
    run_expid.py`")
    S4 --> S5("`**5 · Soumission**
    prediction.py
    zip Codabench`")
```

### Sur Kaggle (recommandé)

1. Créer un notebook Kaggle avec **Accélérateur : GPU T4** et **Internet : activé**.
2. Importer `notebooks/04_solution_finale_v3.ipynb`.
3. Lancer **Run All** (environ 1 h 15).
4. Récupérer `FINAL_T1v3_MMCTRNet.zip` dans `/kaggle/working/` et le soumettre sur Codabench.

### En local (optionnel)

```bash
git clone https://github.com/reczoo/WWW2025_MMCTR_Challenge MMCTR && cd MMCTR
pip install -r requirements.txt
modelscope download --dataset reczoo/MicroLens_1M_x2 --local_dir data/MicroLens_1M_x2

# Tâche 1 — entraîner l'encodeur et brancher ses embeddings (cascade)
python -c "import shutil, task1_v3_embeddings as T1; \
out = T1.run('data/MicroLens_1M_x2', 'item_info_task1_v3.parquet', epochs=3); \
shutil.copy(out, 'data/MicroLens_1M_x2/item_info.parquet')"

# Tâche 2 — entraîner MMCTRNet puis prédire
python run_expid.py  --config config/MMCTR_t1v3 --expid MMCTR_t1v3 --gpu 0
python prediction.py --config config/MMCTR_t1v3 --expid MMCTR_t1v3 --gpu 0
```

> En local, il faut d'abord copier `src/task1_v3_embeddings.py` à la racine, copier `src/my_ctr_model.py` vers `src/MMCTRNet.py` du code officiel, puis créer `config/MMCTR_t1v3`. Le notebook 04 fait toutes ces étapes automatiquement.

---

## 📁 Structure du dépôt

```text
.
├── README.md                          ← ce fichier
├── LICENSE                            ← Apache 2.0
├── requirements.txt
├── notebooks/
│   ├── 01_baseline_din.ipynb          baseline officielle DIN (0,7599)
│   ├── 02_task1_v2_embeddings.ipynb   Tâche 1 v2 : contenu + InfoNCE
│   ├── 03_task2_mmctrnet_v2.ipynb     Tâche 1 v2 → MMCTRNet (0,7934 · test 0,7935)
│   └── 04_solution_finale_v3.ipynb    ⭐ solution finale : Tâche 1 v3 → MMCTRNet (0,8029)
└── src/
    ├── task1_v3_embeddings.py         ⭐ Tâche 1 v3 : encodeur, 2 objectifs, export
    ├── my_ctr_model.py                ⭐ Tâche 2 : MMCTRNet
    └── task1_multimodal_embeddings.py    Tâche 1 v2
```

Les notebooks 01 à 04 suivent l'ordre du travail : baseline → Tâche 1 v2 → MMCTRNet → solution finale. Le notebook 03 a besoin de la sortie du notebook 02. Le notebook 04 est autonome.

---

## 🧪 Historique des expériences

Avant la solution finale, plusieurs pistes ont été testées sur le jeu de validation x2. Chaque ligne change un seul élément. Seules les étapes principales (lignes 1, 7 et 8, plus la Tâche 1 v2) sont gardées dans les notebooks du dépôt.

| # | Embeddings Tâche 1 | Modèle Tâche 2 | AUC valid |
|:---:|---|---|:---:|
| 1 | officiels | DIN (baseline officielle) | 0,7599 |
| 2 | officiels | Transformer–DCNv2 du 1er de 2025, code original | 0,5409 |
| 3 | v1 (texte + image) | DIN | 0,7824 |
| 4 | v1 | Transformer–DCNv2, **masque corrigé** | 0,7835 |
| 5 | v2 (+ tags + embedding officiel) | DIN | 0,7887 |
| 6 | v2 | Transformer–DCNv2, masque corrigé (test : 0,7901) | 0,7889 |
| 7 | v2 | **MMCTRNet** (test : 0,7935) | 0,7934 |
| **8** | **v3** (+ ID, + aide au clic) | **MMCTRNet** | **0,8029** |

### Le bug trouvé : un masque d'attention inversé

Dans le code original du modèle Transformer–DCNv2 (1er de 2025), le masque de padding était transmis à l'envers à PyTorch. Le Transformer regardait donc **le padding au lieu du vrai historique**. Sur l'ancien jeu x1, la fuite cachait ce bug.

```mermaid
flowchart LR
    S("`**Historique**
    0, 0, 0, v12, v87, v5`") --> M("`**Masque du data loader**
    0, 0, 0, 1, 1, 1
    1 = vraie vidéo`")
    M --> O("`**Code original**
    PyTorch lit 1 = ignorer
    seul le padding est lu`")
    M --> F("`**Correction**
    masque inversé : 1 − mask
    le vrai historique est lu`")
    O --> R1("`AUC 0,541`")
    F --> R2("`AUC 0,78+`")
    classDef bad fill:#fdecec,stroke:#e03131,stroke-width:2px,color:#0a1838
    classDef good fill:#e6f8f0,stroke:#1fa971,stroke-width:2px,color:#0a1838
    class O,R1 bad
    class F,R2 good
```

Cette expérience a mené à écrire **MMCTRNet**, qui utilise directement la bonne convention de masque.

---

## 💡 Leçons apprises et perspectives

**Leçons apprises**

1. **Vérifier les données avant de courir après les scores.** Un jeu avec fuite cache la vraie difficulté de la tâche et peut cacher de vrais bugs.
2. **De meilleures représentations battent des modèles plus gros.** Améliorer les embeddings de la Tâche 1 a rapporté plus que changer l'architecture CTR.
3. **Mélanger contenu et signal collaboratif,** avec l'ID-dropout pour garder l'utilité du contenu.
4. **Surveiller le sur-apprentissage.** Les modèles plafonnent après 2 à 3 époques : valider souvent et garder le meilleur checkpoint.

**Pistes non encore testées**

- des encodeurs open source plus puissants sur les titres et les couvertures ;
- des négatifs difficiles et une perte contrastive tenant compte de la popularité ;
- des historiques plus longs dans le Transformer ;
- une étude d'ablation complète de la v3 (sans ID, sans aide au clic, sans similarités).

---

## 📚 Références, remerciements et licence

**Idées utilisées dans ce projet**

- **Challenge, baseline DIN et framework :** [WWW2025_MMCTR_Challenge](https://github.com/reczoo/WWW2025_MMCTR_Challenge), construit sur [FuxiCTR](https://github.com/reczoo/FuxiCTR) (Apache-2.0).
- **Transformer sur l'historique :** *1st Place Solution of WWW 2025 EReL@MIR Workshop Multimodal CTR Prediction Challenge*, [arXiv:2505.03543](https://arxiv.org/abs/2505.03543), code [pinskyrobin/WWW2025_MMCTR](https://github.com/pinskyrobin/WWW2025_MMCTR) (Apache-2.0).
- **Attention ciblée :** DIN — Zhou et al., *Deep Interest Network for Click-Through Rate Prediction*, KDD 2018.
- **Croisements de variables :** DCN-V2 — Wang et al., *DCN V2: Improved Deep & Cross Network*, WWW 2021.
- **Apprentissage contrastif :** perte InfoNCE (van den Oord et al., 2018), utilisée par exemple dans SimCLR et CLIP.
- **Jeu de données :** MicroLens, Westlake University — [MicroLens_1M_x2 sur ModelScope](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2).

**Contribution de ce travail :** la conception de la solution en cascade, l'encodeur de la Tâche 1 v3 (5 sources, centrage L2, ID-dropout, aide au clic), le modèle MMCTRNet (5 résumés de l'historique, CrossNetV2 ‖ DNN), la correction du masque du modèle Transformer–DCNv2, ainsi que les expériences et les soumissions.

Ce projet est publié sous **licence Apache 2.0** (voir [`LICENSE`](LICENSE)). Le code adapté des projets ci-dessus reste sous leurs propres licences Apache-2.0.

**Auteure :** Yasmine Fatih · Master Big Data et Systèmes Intelligents · Faculté des Sciences Dhar El Mahraz (FSDM), Fès, Maroc

**Encadrant :** Pr. El Habib Nfaoui

