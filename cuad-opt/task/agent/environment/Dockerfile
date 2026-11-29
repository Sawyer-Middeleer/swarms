FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates ripgrep jq libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Broad CPU toolkit available locally inside agent sandboxes (mirrors eval workers).
RUN pip install --no-cache-dir \
    pymupdf>=1.25 \
    pdfplumber>=0.11 \
    pypdf>=5.0 \
    rank-bm25>=0.2.2 \
    scikit-learn>=1.5 \
    lightgbm>=4.5 \
    numpy>=1.26 \
    scipy>=1.13 \
    pydantic>=2.7 \
    pydantic-ai>=0.1 \
    openai>=1.60 \
    httpx>=0.27 \
    rapidfuzz>=3.9 \
    joblib>=1.4

# Unpack pinned v0 pipeline repository.
COPY pipeline.bundle /tmp/pipeline.bundle
RUN git clone --branch main /tmp/pipeline.bundle /workspace/pipeline \
    && rm -f /tmp/pipeline.bundle \
    && git -C /workspace/pipeline config user.name "cuad-agent" \
    && git -C /workspace/pipeline config user.email "agent@cuad-opt.local" \
    && pip install --no-cache-dir -e /workspace/pipeline

# Lightweight local sample of 15 CUAD train PDFs + gold labels for instant local iteration.
COPY sample_train /workspace/data/sample_train

# Helper to pull any candidate/main git bundle from world.get_repo_bundle.
RUN printf '#!/usr/bin/env bash\nset -euo pipefail\nBUNDLE_B64="${1:?usage: cuad-sync <bundle.b64>}"\nbase64 -d "$BUNDLE_B64" > /tmp/update.bundle\nREF=$(git bundle list-heads /tmp/update.bundle | head -n1 | awk "{print \$2}")\ngit -C /workspace/pipeline fetch /tmp/update.bundle "${REF}:refs/remotes/origin/synced"\ngit -C /workspace/pipeline reset --hard origin/synced\nrm -f /tmp/update.bundle\n' > /usr/local/bin/cuad-sync \
    && chmod +x /usr/local/bin/cuad-sync

WORKDIR /workspace/pipeline
