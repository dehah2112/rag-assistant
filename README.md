# Assistant RAG de support informatique

Assistant qui répond aux questions d'aide informatique **uniquement à partir d'une documentation**, en **citant ses sources**, et qui **refuse de répondre** quand l'information n'y est pas (au lieu d'inventer).
Le corpus fourni est fictif (entreprise « NovaTech ») : remplace-le par tes propres fichiers `.md`, `.txt` ou `.pdf` dans `data/docs/`.

**Pile :** Python, FastAPI, FAISS, embeddings multilingues (fastembed, ONNX), API de LLM (Anthropic ou compatible OpenAI/Ollama), Docker, pytest.

## Architecture

```
documents ──► découpage (120 mots, chevauchement 30) ──► embeddings ──► index FAISS
                                                                           │
question ──► embedding ──► recherche des k morceaux les plus proches ◄─────┘
                                │
                  score max < seuil ? ──oui──► refus (aucun appel au LLM)
                                │non
                  LLM : « réponds seulement avec les extraits, cite [n] »
                                │
              vérification : réponse sans citation valide ? ──► refus
                                │
                     réponse + sources citées (document, extrait, score)
```

## Démarrage rapide (Windows, invite de commandes)

```bat
cd rag-assistant
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m app.ingest
uvicorn app.main:app --reload
```
Ouvre http://127.0.0.1:8000/docs, puis `POST /ask` avec `{"question": "Comment réinitialiser mon mot de passe ?"}`.
Le premier lancement télécharge le modèle d'embeddings (~120 Mo).

**Sans clé d'API** (`LLM_PROVIDER=none`, par défaut) : l'API renvoie le passage le plus pertinent, cité. C'est utile pour vérifier la recherche.

## Brancher un LLM

Copie `.env.example` en `.env`, puis :

- **Anthropic** : `LLM_PROVIDER=anthropic`, `LLM_API_KEY=...`, `LLM_MODEL=claude-haiku-5-5`
- **Gratuit en local avec Ollama** : installe Ollama, `ollama pull llama3.2`, puis `LLM_PROVIDER=openai`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=llama3.2`

Les variables se lisent dans l'environnement : avec Windows, `set LLM_PROVIDER=anthropic` avant `uvicorn`, ou utilise `docker compose` (qui lit `.env`).

## Docker

```bat
docker compose up --build
```
L'image télécharge le modèle d'embeddings et construit l'index pendant le build. API sur http://localhost:8000.

## Évaluation

```bat
python -m eval.run_eval            :: recherche + refus, gratuit
python -m eval.run_eval --with-llm :: ajoute la génération (utilise ton LLM)
```
Le script mesure :
- **hit@1 / hit@k** : le bon document est-il le 1er, ou parmi les k premiers, pour 17 questions ?
- **le refus** : pour 6 questions hors périmètre, à quel seuil les refuse-t-on sans bloquer les bonnes questions ? Le tableau de seuils sert à choisir `MIN_SCORE`.
- **de bout en bout** (`--with-llm`) : taux de réponses citées, refus corrects, latence moyenne.

### Résultats 

| Mesure | Valeur |
|---|---|
| hit@1 | 15 / 17 (88 %) |
| hit@4 | 17 / 17 (100 %) |
| Seuil choisi (`MIN_SCORE`) | 0,35 |
| Questions valides acceptées | 94 % (16 / 17) |
| Questions hors périmètre refusées | 83 % (5 / 6) |
| Latence de recherche moyenne (sans LLM) | 66 ms |

> Mesures faites sur un petit corpus de démonstration (8 documents, 23 questions). Elles valident le pipeline, mais ne prouvent pas la performance sur un corpus réel. La latence de bout en bout (avec LLM) sera ajoutée après le test avec un modèle.

## Choix de conception (et pourquoi)

- **Refuser avant d'appeler le LLM** : si aucun passage n'est assez proche, aucune génération n'a lieu. C'est moins cher et cela supprime les hallucinations sur les questions hors sujet.
- **Vérifier les citations** : une réponse sans numéro de source valide est rejetée. Les sources renvoyées sont uniquement celles que le modèle a citées.
- **FAISS `IndexFlatIP` + vecteurs normalisés** : le produit scalaire équivaut à la similarité cosinus ; recherche exacte, suffisante pour quelques milliers de morceaux.
- **Température 0** et consigne stricte : réponses reproductibles.
- **Injection de prompt** : les extraits sont délimités et présentés comme des données, avec la consigne d'ignorer les ordres qu'ils contiennent. Ce n'est pas une garantie complète.
- **Journaux JSON** par requête : score, refus, latence, tokens (pour suivre coût et qualité).

## Limites et pistes

- Découpage par nombre de mots : pas de découpage par titres.
- Pas de re-classement (reranker) ni de recherche hybride (mots-clés + vecteurs).
- Jeu de test petit (23 questions) : les pourcentages sont indicatifs.
- Pas d'authentification sur l'API.

## Tests

```bat
python -m pytest
```
Les tests utilisent `EMBEDDER=tfidf` (hors ligne) et un faux LLM.
