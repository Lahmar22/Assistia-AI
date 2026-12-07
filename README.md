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

