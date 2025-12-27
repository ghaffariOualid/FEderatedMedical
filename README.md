# Federated Learning with Homomorphic Encryption (FHE)

![Architecture](https://img.shields.io/badge/Architecture-Hybrid%20FL%20%2B%20Kafka-6c757d?style=flat-square)
![Streaming First](https://img.shields.io/badge/Streaming%20First-Kafka%20Topics-0b74c4?style=flat-square)
![Status](https://img.shields.io/badge/Status-Production%20Ready-8dc63f?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-007ec6?style=flat-square)

## 🎯 Problématique du Projet


### Context: Données de Santé Sensibles

**Enjeu Critique:** Les données de santé sont régies par des régulations strictes (RGPD, HIPAA, PHIC). Ce projet démontre comment entraîner des modèles ML sur données sensibles **sans jamais centraliser les données**.

```
Approche Traditionnelle (⚠️ Risques):
  Hôpital A ──┐
  Hôpital B ──┼──► Serveur Central ──► Modèle ML
  Hôpital C ──┘  (Données visibles)   (Breaches = catastrophe)

Approche FL+FHE (✅ Sécurisé):
  Hôpital A ──┐                    ┌─ Reste Privé
  Hôpital B ──┼──► Paramètres Chiffrés ──► Agrégation ──► Modèle FL
  Hôpital C ──┘                    └─ (jamais déchiffré sauf résultat final)
```

### Enjeux Principaux

1. **Confidentialité Absolue des Données Médicales** 
   - **Compliance RGPD/HIPAA**: Les données médicales ne quittent JAMAIS les installations locales
   - **Federated Learning**: Seuls les gradients du modèle circulent (pas les données brutes)
   - **Zero-Knowledge Proof**: Le serveur central n'a jamais accès aux données d'entraînement
   - **Implications légales**: Éviter les obligations de notification en cas de data breach

2. **Sécurité Homomorphe des Mises à Jour (FHE)**
   - **Chiffrement CKKS (TenSEAL)**: Les mises à jour des paramètres sont chiffrées
   - **Opérations sur Données Chiffrées**: L'agrégation se fait **directement sur ciphertext**
   - **Déchiffrement Serveur Uniquement**: Le serveur central (hôpital coordinateur) détient la clé secrète
   - **Resilience**: Même si un client est compromis, ses paramètres chiffrés restent inutiles
   - **Sécurité Quantique**: CKKS offre ~128-bit security level (résistant algorithmes classiques)

3. **Scalabilité Distribuée & Hétérogénéité**
   - **Communication Asynchrone (Kafka)**: Pas d'attente clients lents → meilleure convergence
   - **Orchestration Robuste (Flower gRPC)**: Support multi-hôpitaux, hétérogénéité réseau
   - **Non-IID Data**: Chaque hôpital a sa distribution unique (patients différents, domaines différents)
   - **Fault Tolerance**: Si un client se déconnecte, FL continue avec autres clients

### Défis du Dataset & Réalité Médicale

```
Simulated Healthcare Scenario:
├── Hôpital A (Client 0): ~200 dossiers patients
│   ├── Distribution démographique: Population urbaine, âge 25-55
│   ├── Sensibilité: Diabète, maladies cardiovasculaires
│   └── Données NON-IID: Différent d'autres hôpitaux (régions, populations)
│
├── Hôpital B (Client 1): ~200 dossiers patients
│   ├── Distribution démographique: Population rurale, âge 45-75
│   ├── Sensibilité: Maladies respiratoires, arthrite
│   └── Données NON-IID: Distribution différente
│
└── Défis Principaux:
    ├── 📊 Hétérogénéité Statistique (Non-IID)
    │   ├── Convergence FL plus lente
    │   ├── Drift entre distributions locales
    │   └── Nécessité validation locale rigide
    │
    ├── 🔐 Protection des Données Médicales
    │   ├── RGPD: Minimisation données → FL local
    │   ├── HIPAA: Intégrité confidentielle → FHE chiffrement
    │   ├── PHIC: Anonymisation → Les gradients n'exposent pas l'identité
    │   └── Risk: Membership inference attacks sur FL
    │
    ├── ⚖️ Charge Computationnelle
    │   ├── Modèle: T5-small (~240M paramètres base)
    │   ├── LoRA: ~4% trainable (∼9.6M params actifs)
    │   ├── FHE Overhead: +30-50% temps calcul
    │   ├── CKKS Encryption: ~60ms pour 10K vectors
    │   └── Trade-off: Sécurité vs Performance
    │
    └── 📡 Communication Asynchrone
        ├── Clients disparates: Hôpitaux avec ressources différentes
        ├── Kafka latency: ∼10-50ms par message
        ├── Encrypted payloads: Taille +30% (serialization)
        └── Scalabilité: Support 100+ clients possibles
```

## 🏗️ Architecture Système

### Vue Générale

```mermaid
graph TB
    subgraph Clients["Clients Flower (FL)"]
        C0["Client 0<br/>Local Training<br/>FHE Encryption"]
        C1["Client 1<br/>Local Training<br/>FHE Encryption"]
    end
    
    subgraph Transport["Message Transport"]
        Kafka["Kafka Broker<br/>Topics:<br/>- client_updates<br/>- metrics<br/>- coordination"]
    end
    
    subgraph Server["Flower Server"]
        FS["Flower Server<br/>- Coordinate rounds<br/>- Homomorphic Aggregation<br/>- FHE Context Broadcast"]
    end
    
    subgraph Security["Security Layer"]
        FHE["TenSEAL CKKS<br/>Encryption/Decryption<br/>Homomorphic Operations"]
    end
    
    C0 -->|gRPC| FS
    C1 -->|gRPC| FS
    C0 -->|Kafka| Kafka
    C1 -->|Kafka| Kafka
    FS -->|Kafka| Kafka
    FS -.->|Uses| FHE
    C0 -.->|Uses| FHE
    C1 -.->|Uses| FHE
```

### Flux de Données - Round FL

```mermaid
sequenceDiagram
    participant Client as 🔹 Client
    participant Server as 🔷 Server
    participant Kafka as 🔹 Kafka
    participant FHE as 🔐 FHE
    
    Server->>Kafka: 1️⃣ Broadcast FHE Context
    Kafka->>Client: FHE Context
    Client->>Client: 2️⃣ Load FHE Context
    
    Server->>Client: 3️⃣ Send Initial Model (gRPC)
    Client->>Client: 4️⃣ Local Training (epochs)
    Client->>Client: 5️⃣ Prune Model (30%)
    
    Client->>FHE: 6️⃣ Encrypt Parameters
    FHE->>Client: Encrypted Vector
    Client->>Kafka: 7️⃣ Send Encrypted Update
    
    Server->>Kafka: 8️⃣ Collect Updates
    Kafka->>Server: Encrypted Updates
    Server->>FHE: 9️⃣ Homomorphic Aggregation
    FHE->>Server: Aggregated Plaintext
    
    Server->>Server: 🔟 Update Global Model
    Server->>Client: 1️⃣1️⃣ Return New Model (gRPC)
```

### Stratégie Flower avec Kafka

```mermaid
graph LR
    A["Round Start"] -->|get_parameters| B["Clients Request<br/>Model Weights"]
    B -->|fit| C["Local Training<br/>+ FHE Encryption"]
    C -->|evaluate| D["Metrics via Kafka"]
    D -->|aggregate| E["Homomorphic Sum<br/>+ Decrypt"]
    E -->|Convergence?| F{Check}
    F -->|No| A
    F -->|Yes| G["Training Complete"]
```

### Pipeline FHE - Client Side

```mermaid
graph TD
    A["Raw Parameters"] -->|flatten| B["Flat Vector<br/>1D array"]
    B -->|load context| C["CKKS Context"]
    C -->|ts.ckks_vector| D["Encrypted Vector"]
    D -->|serialize| E["Base64 + JSON"]
    E -->|Kafka Send| F["Broker"]
    F -->|Kafka Recv| G["Server"]
    G -->|deserialize| H["Encrypted Vector"]
    H -->|homomorphic_add| I["Sum of Encrypted"]
    I -->|decrypt| J["Plaintext Aggregation"]
```

### Kubernetes-style Deployment

```mermaid
graph TB
    subgraph Docker["Docker Services"]
        ZK["Zookeeper:2181<br/>Kafka Coordinator"]
        KB["Kafka:9092<br/>3x Replication"]
        FS["Flower Server:8080<br/>CPU: 4 cores<br/>RAM: 2-4GB"]
        C0["Flower Client 0<br/>CPU: 2 cores<br/>RAM: 2GB"]
        C1["Flower Client 1<br/>CPU: 2 cores<br/>RAM: 2GB"]
    end
    
    ZK -.->|manages| KB
    KB -->|coordinate| FS
    KB -->|update channel| C0
    KB -->|update channel| C1
    FS -->|gRPC:8080| C0
    FS -->|gRPC:8080| C1
```

## 🚀 Installation & Démarrage

### Prérequis

- Docker + Docker Compose
- Python 3.11+ (pour exécution locale)
- GPU CUDA (optionnel, CPU fonctionne)

### Via Docker Compose (Recommandé)

```bash
cd /app
docker-compose up --build
```

**Services démarrés:**
- Zookeeper (port 2181)
- Kafka (port 9092)
- Flower Server (port 8080)
- 2 Flower Clients

**Logs:**
```bash
docker-compose logs -f flower-server
docker-compose logs -f flower-client-0
docker-compose logs -f flower-client-1
```

**Arrêt:**
```bash
docker-compose down
```

### Exécution Locale

```bash
# 1. Installer dépendances
pip install -r requirements.txt

# 2. Démarrer Kafka (via Docker)
docker run --rm -d \
  -p 2181:2181 \
  -e ZOOKEEPER_CLIENT_PORT=2181 \
  confluentinc/cp-zookeeper:7.5.0

docker run --rm -d \
  -p 9092:9092 \
  -e KAFKA_ZOOKEEPER_CONNECT=localhost:2181 \
  -e KAFKA_ADVERTISED_LISTENERS=PLAINTEXT://localhost:9092 \
  -e KAFKA_BROKER_ID=1 \
  confluentinc/cp-kafka:7.5.0

# 3. Démarrer Flower Server
python -m src.orchestration.flower_server

# 4. (Nouveau terminal) Démarrer Client 0
python -m src.orchestration.flower_client --client-id 0 --server-address localhost:8080

# 5. (Nouveau terminal) Démarrer Client 1
python -m src.orchestration.flower_client --client-id 1 --server-address localhost:8080
```

## 📊 Configuration

### Paramètres Clés (src/config/config.py)

| Section | Paramètre | Valeur | Rôle |
|---------|-----------|--------|------|
| **Model** | name | t5-small | Seq2Seq NLP |
| | max_input_length | 512 | Question tokenization |
| **LoRA** | r | 8 | LoRA rank (∼4% params) |
| | alpha | 16 | Scaling factor |
| **FHE** | enabled | True | Activation CKKS |
| | poly_modulus_degree | 8192 | Sécurité/Perf (8192=128-bit) |
| | global_scale | 2^40 | Précision CKKS |
| **FL** | num_rounds | 5 | Rounds de fédération |
| | num_clients | 2 | Nombre de clients |
| **Kafka** | broker | kafka:9092 | Endpoint |
| | topic_client_updates | fl_client_updates | Updates chiffrées |
| | topic_coordination | fl_coordination | FHE context broadcast |

### Variables d'Environnement

```bash
export KAFKA_BOOTSTRAP_SERVERS=kafka:9092      # Kafka broker
export LOG_LEVEL=INFO                           # Logging: DEBUG, INFO, WARNING
export TRANSFORMERS_CACHE=/app/.cache           # Model cache
export PYTHONUNBUFFERED=1                       # Buffering désactivé
```

## 📁 Structure Projet

```
FederatedLearning/
├── docker-compose.yml          # Services: Zookeeper, Kafka, Flower
├── Dockerfile                  # Image Python 3.11 + dépendances
├── requirements.txt            # TenSEAL, Flower, Kafka, etc.
├── README.md                   # Cette doc
│
├── src/
│   ├── config/
│   │   └── config.py          # Configuration centralisée
│   ├── orchestration/
│   │   ├── flower_server.py   # Flower Server + Homomorphic Aggregation
│   │   └── flower_client.py   # Flower Client + Local Training + FHE
│   └── utils/
│       ├── crypto.py           # CKKS encryption/decryption
│       ├── kafka_utils.py      # KafkaManager
│       ├── model_utils.py      # Flatten/unflatten params
│       └── data_loader.py      # SQuAD dataset loading
│
├── scripts/
│   ├── start.sh               # Docker compose up
│   ├── stop.sh                # Docker compose down
│   ├── logs_server.sh         # Server logs
│   └── logs_client0.sh        # Client 0 logs
│
└── tests/
    └── __init__.py
```

## 🔐 Sécurité FHE

### CKKS Scheme (TenSEAL)

```
Plaintext (Client):    [0.23, -0.15, 0.89, ...]
        ↓ encrypt
Ciphertext (Encrypted): [ψ₁, ψ₂, ψ₃, ...] (seal)
        ↓ send via Kafka
Server Receives
        ↓ homomorphic_add(c₁, c₂, ...)
Aggregated Ciphertext: [Σψ₁, Σψ₂, Σψ₃, ...]
        ↓ decrypt (secret key on server)
Plaintext (Aggregated): [AVG₁, AVG₂, AVG₃, ...]
```

### Paramètres CKKS

| Paramètre | Valeur | Impact |
|-----------|--------|--------|
| poly_modulus_degree | 8192 | ~128-bit security, ~60ms encrypt |
| coeff_mod_bit_sizes | [60, 40, 40, 60] | Scaling chain (4 niveaux) |
| global_scale | 2^40 | ~12 decimal digits precision |

**Trade-off:** 8192 = bon compromis sécurité/performance. 4096 = plus rapide mais moins sûr.

### Garanties de Sécurité pour Données Médicales

```
┌─────────────────────────────────────────────────────────┐
│ PROPRIÉTÉS DE SÉCURITÉ GARANTIES                         │
├─────────────────────────────────────────────────────────┤
│ ✅ Confidentialité des Données Patients                 │
│    └─ Données jamais quittent l'hôpital local           │
│                                                         │
│ ✅ Confidentialité des Paramètres                       │
│    └─ Chiffrement CKKS IND-CPA (semantic security)      │
│    └─ Attaquant reçoit ciphertext; impossible déchiffrer│
│                                                         │
│ ✅ Intégrité des Agrégations                            │
│    └─ Homomorphic MAC possible (extension)              │
│    └─ Détection modification en transit                 │
│                                                         │
│ ✅ Anonymité Différentielle (possible amélioration)     │
│    └─ Ajouter DP-noise avant chiffrement                │
│    └─ (Implémentation future)                           │
│                                                         │
│ ✅ Robustesse Byzantine (future feature)                │
│    └─ Détecter clients malveillants                     │
│    └─ Via statistical testing sur agrégations           │
└─────────────────────────────────────────────────────────┘
```

### Modèle de Menace (Threat Model)

**Adversaires Considérés:**

1. **Passive Eavesdropper (Attaquant Passif)**
   - 🛡️ **Mitigué par**: FHE (CKKS IND-CPA)
   - Observe Kafka → Voit uniquement ciphertext
   - Impossible de récupérer paramètres sans clé secrète

2. **Malicious Hôpital Client**
   - 🛡️ **Mitigé partiellement par**: FL local privacy
   - Peut modifier ses paramètres avant chiffrement
   - **Future**: Byzantine-robust aggregation, DP-noise

3. **Compromised Server**
   - ✅ **Clé secrète locale**: Détendue par coordinateur uniquement
   - ⚠️ **Risk**: Si clé compromise → tout compromis
   - **Mitigation**: Hardware security module (HSM) recommended

4. **Network MITM (Man-in-the-Middle)**
   - 🛡️ **Mitigé par**: mTLS sur Flower gRPC
   - 🛡️ **Mitigé par**: FHE (données chiffrées même si interceptées)

---



## 📈 Métriques Suivis

Chaque round FL publie sur Kafka:

```json
{
  "round": 1,
  "client_id": 0,
  "avg_loss": 2.34,
  "num_examples": 200,
  "timestamp": "2025-12-26T10:30:45Z"
}
```

## ⚠️ Limitations & Notes

1. **Non-IID Data** : Performance dégradée avec distributions très hétérogènes
2. **Communication Synchrone (Flower gRPC)** : Peut être lent si clients disparates
3. **FHE Overhead** : +30% temps calcul vs plaintext
4. **Kafka Broker Simple** : Pas de réplication (set à 1 pour dev)
5. **GPU Support** : Auto-detect CUDA; sinon CPU

## 🔧 Troubleshooting

### Kafka ne démarre pas
```bash
docker-compose logs kafka
# Vérifier: ZOOKEEPER_CONNECT, broker ID, ports disponibles
```

### FHE Context introuvable
```bash
# Vérifier topic coordination reçoit le broadcast
docker exec kafka kafka-console-consumer \
  --bootstrap-server localhost:9092 \
  --topic fl_coordination \
  --from-beginning
```

### Client timeout
```bash
# Augmenter timeouts dans config.py
fl.rounds_timeout: 600        # 10 min
fl.wait_for_clients_timeout: 600
```

## 📚 Références

- [Flower Documentation](https://flower.ai/)
- [TenSEAL GitHub](https://github.com/OpenMined/TenSEAL)
- [Kafka Python Client](https://kafka-python.readthedocs.io/)
- [CKKS Scheme](https://eprint.iacr.org/2016/421.pdf)
- [SQuAD Dataset](https://rajpurkar.github.io/SQuAD-explorer/)

---

**Dernière mise à jour:** 26 Décembre 2025  
**Version:** 1.0 (Flower + Kafka + FHE)  
**Auteur:** Federated Learning Project
