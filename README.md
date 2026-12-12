# Chatbot de service client e-commerce basé sur LLM

Projet de développement d'un chatbot intelligent pour automatiser le service client d'une entreprise de commerce en ligne. Le chatbot répond aux demandes concernant les commandes, les paiements, les remboursements, les livraisons et la gestion des comptes.

## Objectifs

- Préparer un dataset conversationnel orienté service client
- Comprendre les architectures Transformers
- Adapter un modèle de langage pré-entraîné avec **LoRA**
- Expérimenter **QLoRA** pour réduire la consommation mémoire
- Évaluer la qualité des réponses générées
- Utiliser **vLLM** pour optimiser l'inférence


## Installation

```bash
git clone <url-du-depot>
cd <nom-du-projet>
python3 -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Concepts clés

- **Transformers** : architecture basée sur le mécanisme d'attention, à la base des LLM modernes.
- **LoRA** (Low-Rank Adaptation) : ajoute de petites matrices entraînables aux couches du modèle, sans modifier les poids d'origine.
- **QLoRA** : combine LoRA avec une quantification 4 bits du modèle de base pour réduire fortement l'empreinte mémoire.
- **vLLM** : moteur d'inférence optimisé (PagedAttention, batching continu) pour un débit élevé.

## Inférence optimisée avec vLLM

### PagedAttention, KV Cache et Continuous Batching

- **PagedAttention** découpe le KV Cache en blocs mémoire non contigus. Cela réduit la
  fragmentation et permet à vLLM de servir davantage de requêtes sur le même GPU.
- Le **KV Cache** stocke les clés et valeurs calculées pendant la génération afin
  d'éviter de recalculer l'historique de chaque séquence.
- Le **Continuous Batching** ajoute ou retire des requêtes à chaque itération du
  scheduler. Contrairement à un batch fixe, il utilise efficacement les ressources
  même quand les longueurs de réponse varient.

### Déployer le modèle fine-tuné

Le modèle final peut être déployé comme un LoRA au-dessus du modèle Qwen de base :

```bash
python src/vllm.py serve \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter ./lora_finetuned_model \
  --host 0.0.0.0 \
  --port 8000
```

Pour un modèle fusionné ou un modèle Hugging Face complet, omettre l'adaptateur :

```bash
python src/vllm.py serve \
  --model ./models/assistia_merged \
  --adapter ""
```

L'API est compatible avec l'API OpenAI. Exemple :

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "assistia",
    "messages": [{"role": "user", "content": "Ou est ma commande ?"}],
    "stream": true,
    "max_tokens": 128
  }'
```

Avec Docker Compose :

```bash
docker compose up vllm
```

### Comparer Transformers et vLLM

Lancer un serveur vLLM, puis exécuter le benchmark:

```bash
python src/vllm.py serve --port 8000
python src/vllm.py benchmark \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --vllm-model assistia \
  --prompts prompts.txt \
  --concurrency 4 \
  --max-tokens 128 \
  --output benchmark.csv
```

Le script mesure pour chaque moteur:

| Métrique | Description |
|---|---|
| Temps de réponse | Durée totale d'une génération |
| TTFT | Temps écoulé jusqu'au premier jeton généré |
| Throughput | Nombre approximatif de jetons générés par seconde |
| Mémoire GPU | Mémoire GPU utilisée, relevée avec `nvidia-smi` |

Le benchmark doit être exécuté sur le même GPU, avec les mêmes prompts,
`max_tokens`, température et charge concurrente pour rester comparable.

## Interface Streamlit et Docker

L'interface conserve les messages dans l'historique de session et envoie la
conversation complète à l'API vLLM. En local, démarrer vLLM puis lancer :

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Par défaut, l'interface appelle `http://localhost:8000/v1` avec le modèle
`assistia`. Ces valeurs peuvent être configurées avec `VLLM_API_BASE` et
`VLLM_MODEL`, ou depuis la barre latérale.

Pour démarrer l'API vLLM et l'interface ensemble dans Docker :

```bash
docker compose up --build
```

L'interface est disponible sur `http://localhost:8501`. Le service Streamlit
attend que l'endpoint de santé de vLLM soit prêt. Ce déploiement nécessite
Docker Compose et le runtime NVIDIA configuré pour le conteneur vLLM. Le
conteneur Streamlit utilise le fichier léger `dashboard/requirements.txt` ;
`requirements.txt` à la racine conserve également les dépendances du projet
d'entraînement et d'inférence.

