# Flower Federated Learning – Kaapana Workflow Extension

Diese README beschreibt, wie die **Flower-basierte Föderations-Simulation** als **Kaapana-Workflow** bereitgestellt, parametrisiert und ausgeführt wird. Ziel ist ein **lauffähiger Prototyp** (Server + mehrere Clients als getrennte Pods), dessen Ergebnisse als Artefakte (CSV/ZIP) persistiert werden.

---

## 1) Voraussetzungen

* **Laufende Kaapana-Installation** (Cluster + UI erreichbar).
* **Container Registry** (z. B. GitLab Container Registry) mit gültigen **Credentials**.
* **Docker** (zum Bauen der Images) und Zugriff auf die Registry (`docker login …`).
* Optional: **Helm** (falls Installation der Extension via Helm-Chart erfolgen soll).

> Hinweis: Die GPU-Zuteilung ist in diesem Prototyp **nicht** parallel für mehrere Pods konfiguriert. Der Workflow läuft CPU/Single-GPU-orientiert.

---

## 2) Repository-Struktur (Auszug)

```
extension/
 ├─ processing-containers/
 │   ├─ flower-server/
 │   │   ├─ Dockerfile
 │   │   └─ files/ (server_app.py, utils-package, requirements.txt, …)
 │   ├─ flower-client/
 │   │   ├─ Dockerfile
 │   │   └─ files/ (client_app.py, utils-package, requirements.txt, …)
 │   ├─ dataprovider/
 │   │   ├─ Dockerfile
 │   │   └─ files/ (prepare_dataset.py, …)
 │   ├─ wait-for-server/
 │   └─ …
 ├─ helm/flower-simulation/        # Helm-Chart der Workflow-Extension
 │   ├─ templates/ (DAG, Operatoren, RBAC, NetworkPolicies, …)
 │   └─ values.yaml                 # Registry, Tag, UI-Form, ENV-Mapping
 └─ dag/flower_simulation.py       # Airflow-DAG (DataProvider → Server → Clients → Upload → Clean)
```

**Operatoren im DAG**

* `DataProviderOperator` – erzeugt Partitionen (Dirichlet) und legt sie im Shared Volume ab.
* `WaitForServerOperator` – Health-Check auf Server-Endpoint.
* `FlowerServerOperator` – startet den gRPC-Server.
* `FlowerClientOperator` – startet Clients, lädt Partition `CLIENT_ID`.
* `MinioOperator` – sammelt Metrik-CSV/Logs, zippt und lädt in MinIO hoch.
* `LocalWorkflowCleanerOperator` – räumt temporäre Dateien auf.

---

## 3) Images bauen & pushen

> Ersetze `<registry>`, `<project>`, `<version>` mit deinen Werten.

```bash
# Beispiel: Tag & Push für jeden Processing-Container
export REGISTRY=<registry>/<project>
export VERSION=<version>          # i. d. R. KAAPANA_BUILD_VERSION

# Server
docker build -t ${REGISTRY}/flower-server:${VERSION} extension/processing-containers/flower-server
docker push ${REGISTRY}/flower-server:${VERSION}

# Client
docker build -t ${REGISTRY}/flower-client:${VERSION} extension/processing-containers/flower-client
docker push ${REGISTRY}/flower-client:${VERSION}

# Dataprovider
docker build -t ${REGISTRY}/dataprovider:${VERSION} extension/processing-containers/dataprovider
docker push ${REGISTRY}/dataprovider:${VERSION}

# Wait-for-server
docker build -t ${REGISTRY}/wait-for-server:${VERSION} extension/processing-containers/wait-for-server
docker push ${REGISTRY}/wait-for-server:${VERSION}
```

> Die Dockerfiles installieren PyTorch/Flower und kopieren die **Startskripte** (`server_app.py`, `client_app.py`) sowie ein gemeinsames **Utils-Package** in die Images. Abhängigkeiten werden aus `requirements.txt` installiert.

---

## 4) Extension installieren (Helm)

Passe in `helm/flower-simulation/values.yaml` mindestens an:

* `image.registry`: `<registry>/<project>`
* `image.tag`: `<version>`
* `imagePullSecrets`: Name des Registry-Secrets (falls privat)
* (optional) Standard-Werte für UI-Form (z. B. `num_clients`, `num_rounds`)

Installation:

```bash
helm upgrade --install flower-simulation helm/flower-simulation \
  --namespace <kaapana-namespace> \
  --create-namespace
```

> Alternativ kann die Extension mit Kaapana-Build-Skripten integriert werden; entscheidend ist, dass der DAG, die Operatoren und die Image-Referenzen im Cluster verfügbar sind.

---

## 5) Workflow ausführen (Kaapana UI)

1. **Kaapana UI → Workflows → Workflow Execution**
2. **Workflow wählen:** `flower-simulation`
3. **Parameter setzen (UI-Form):**

   * **FL Aggregation Strategy:** `FedAvg` | `FedProx` | `FedAdam`
   * **Number of Federated Rounds**, **Number of Local Epochs**
   * **Eta (Client-LR)**, **Proximal μ** (FedProx)
   * **Beta1/Beta2**, **Eta for Adam on server** (FedAdam)
   * **Seed** (für Partitionierung)
   * (Optional) **Dataset name** – *der Prototyp nutzt aktuell einen vorgeladenen **TissueMNIST**-Datensatz im Container; DICOM-Ingest kann in zukünftigen Versionen konfiguriert werden.*
4. **Start Workflow** klicken.

**Ablauf (automatisch):**
`dataprovider` → `wait-for-server` + `flower-server` → `flower-client-*` → `upload-accuracy-results` → `workflow-cleaner`.

**Artefakte:**
CSV-Metriken und Logs werden gesammelt, **gezipt** und mit **Run-ID/Zeitstempel** in **MinIO** hochgeladen. Die Run-ID ermöglicht eine eindeutige Zuordnung in der Ergebnisdokumentation.

---

## 6) Parametrisierung (ENV → Skripte)

Die im UI gesetzten Werte werden als **ENV-Variablen** in die Pods injiziert (Beispiele):

```text
FL_ALGORITHM = FedAvg|FedProx|FedAdam
FL_NUM_ROUNDS = 30
LOCAL_EPOCHS = 1
CLIENT_LR = 0.001
PROXIMAL_MU = 0.1
BETA1 = 0.9
BETA2 = 0.99
SERVER_LR = 0.001
SEED = 42
CLIENT_ID = 0..N-1     # vom Operator gesetzt
FLOWER_SERVER = flower-server:8080
WORKFLOW_DIR, OPERATOR_IN_DIR, OPERATOR_OUT_DIR  # Volumes/Mounts
```

Die Server-/Client-Skripte lesen diese Variablen (z. B. `os.environ.get(...)`) und konfigurieren damit **Strategie**, **Hyperparameter**, **Datenpfade** und die **Netzwerkadresse**.

---

## 7) Netzwerk & Speicher

* **Kommunikation:** gRPC innerhalb desselben **Kubernetes-Namespaces** (Service‐Adresse des Servers, z. B. `flower-server:8080`).
* **Datenablage:** Gemeinsames **Shared Volume (PVC)** für Eingabe/Output des DataProviders sowie CSV/Logs; der Cleaner löscht temporäre Dateien nach dem Lauf.

---

## 8) Grenzen des aktuellen Prototyps

* **Datenquelle:** Noch **kein DICOM-Ingest** aus Kaapana; aktuell **HF/Arrow** (TissueMNIST) im Image.
* **GPU-Zuteilung:** Keine parallele Multi-Pod-GPU-Konfiguration; Showcase läuft CPU/Single-GPU-orientiert.
* **Betrieb/Compliance:** Security (Secure Aggregation/DP), Monitoring, Straggler-Handling, Auditing sind nicht Teil des Prototyps.

---

## 9) Troubleshooting

* **Pods „ImagePullBackOff“** → Registry-Login prüfen, `imagePullSecrets` im Namespace vorhanden? Image-Tag korrekt?
* **Clients verbinden sich nicht** → Stimmt `FLOWER_SERVER` (Service-Name/Port)? Läuft der Server-Pod? Namespace identisch?
* **DAG startet Clients zu früh** → `wait-for-server` als Abhängigkeit der Clients gesetzt? Health-Check-Endpoint erreichbar?
* **Keine Artefakte in MinIO** → MinIO-Credentials/Endpoint prüfen; Operator-Logs ansehen; Pfade `WORKFLOW_DIR/OPERATOR_OUT_DIR` korrekt?
* **Out-of-Memory** → Batchgröße/Runden reduzieren; Pods mit passenden Requests/Limits versehen.

