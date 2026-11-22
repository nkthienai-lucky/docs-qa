FROM python:3.12-slim AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# Preserve locked versions; replace both torch and torchvision with CPU wheels.
RUN uv export --frozen --no-dev --no-emit-project --no-hashes --no-annotate --no-header > /tmp/locked.txt \
    && python -c 'from pathlib import Path; p=Path("/tmp/locked.txt"); p.write_text("\n".join(s for s in p.read_text().splitlines() if not s.startswith(("torch==", "torchvision==", "triton==", "nvidia-", "cuda-"))))' \
    && uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache --no-deps -r /tmp/locked.txt \
    && uv pip install --python /app/.venv/bin/python --no-cache --no-deps --torch-backend cpu 'torch==2.15.0' 'torchvision==0.29.2'
COPY src ./src
RUN uv pip install --python /app/.venv/bin/python --no-cache --no-deps .

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends util-linux libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home docsqa
WORKDIR /app
COPY --from=dependencies /app/.venv /app/.venv
COPY scripts ./scripts
ENV PATH="/app/.venv/bin:/usr/local/bin:/usr/bin:/bin" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Exercise PDF image imports and native ops in the final runtime, without model downloads.
RUN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -c 'import torch, torchvision; from torchvision.ops import nms; from transformers import AutoImageProcessor; assert torch.__version__.endswith("+cpu") and torchvision.__version__.endswith("+cpu"); assert nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([1.]), 0.5).tolist() == [0]'
USER docsqa
CMD ["sh", "scripts/container_start.sh"]
