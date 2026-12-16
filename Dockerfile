# syntax=docker/dockerfile:1.7
# The final entry of team Chans (image tag v37g, digest sha256:4ae79cf966dad42057161e752d962cea95d6c94abca24d50c4b9343c3b05f5af)
# as one build from public sources.
#
# The submitted image was built in steps, each one `FROM` the previous image. This file states the same content in one
# place. v37e is v36e with a newer serving/molmobot_serving/server.py and the five lab-scene switches; v37g is v37e
# with a newer server.py again and the one switch in the last ENV block. The other files and switches are v36e's. See
# "Status" in README.md for what was compared.
#
# Build from the root of a checkout of github.com/Positronic-Robotics/positronic (commit
# e625d5148442fda9d229ab647932370252ba606f, v0.4.2-5-ge625d514, was used), which provides the `wire` and `model_server`
# packages:
#
#   docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
#       --build-context serving=<this repo>/serving \
#       --build-context weights=<weights dir> \
#       --build-arg PI05_IMAGE=<pi0.5 image> \
#       -f <this repo>/Dockerfile -t <you>/molmobot-droid:v37g .
#
# PI05_IMAGE is positronic's stock pi0.5 DROID joint-position policy image, built from the same checkout with
#   docker build -f docker/Dockerfile.serve-pi05-droid -t pi05-droid:local .
# Only its Python, its /.venv, /openpi and /opt/positronic/openpi-data (openpi's cached tokenizer) are taken from it.
# Its stock checkpoint, /opt/positronic/checkpoints/pi05_droid_jointpos/0 (fetched by that Dockerfile from
# gs://openpi-assets-simeval/pi05_droid_jointpos), is the second input of the mix below.
#
# The `weights` context holds:
#   molmobot-ckpt/  allenai/MolmoBot-DROID at cbe6ec358958d07ddfb20d3aa54e560e9e1b18c9
#                   (model.pt sha256 db2c62ccdd6773fb4fffad87ed52d299f5f0fc636290133b16150e942f36576d)
#   hf/             HF_HOME with the tokenizer files of Qwen/Qwen3-4B-Instruct-2507 at
#                   cdbee75f17c01a7cc42f958dc650907174af0554 and its refs/main
#   pick-delta/     allenai/MolmoBot-Img-DROID as a difference from molmobot-ckpt, made by
#                   tools/make_pick_delta.py <molmobot-ckpt> <img ckpt> <out> q5 128   (config.yaml, pick_delta.pt)
#                   (the Img-DROID model.pt we used has sha256
#                   b6e5a58c828057e2df7370e18aeb6c2c6f3919c82ae912f66ac979b3ee462400)
#   pi05-mix/       0.75 x the PolaRiS pi0.5 checkpoint (gs://openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris)
#                   + 0.25 x the stock pi05_droid_jointpos of PI05_IMAGE, made inside PI05_IMAGE by
#                   tools/soup.py <polaris dir> /opt/positronic/checkpoints/pi05_droid_jointpos/0 0.25 <out>
#                   (params/, assets/)
# README.md lists checksums of the two made folders, to check a rebuild against the submitted image.

ARG MOLMOBOT_COMMIT=33c0ca77bf6062a23d60ffd4a6859334c4a46d30
ARG PI05_IMAGE=pi05-droid:local

FROM ${PI05_IMAGE} AS pi05

# MolmoBot in its own Python 3.11 environment. MolmoBot locks torch 2.7.1 from PyPI (CUDA 12.6). The platform's
# RTX PRO 6000 is sm_120, so the same torch comes from the CUDA 12.8 index; every other pin follows MolmoBot's uv.lock.
FROM python:3.11-slim-bookworm AS molmobot
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ENV UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 UV_PYTHON_DOWNLOADS=never
ARG MOLMOBOT_COMMIT
RUN mkdir -p /opt/molmobot \
 && curl -fsSL "https://github.com/allenai/MolmoBot/archive/${MOLMOBOT_COMMIT}.tar.gz" | tar -xz -C /opt/molmobot --strip-components=1
WORKDIR /opt/molmobot/MolmoBot
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-hashes --no-dev --no-emit-project --format requirements-txt -o /tmp/requirements.txt \
 && grep -vE '^(torch|torchvision|triton|nvidia-[a-z0-9-]+)[=<> ]' /tmp/requirements.txt > /tmp/requirements-no-torch.txt \
 && uv venv /opt/molmobot-venv --python /usr/local/bin/python3.11 \
 && uv pip install --python /opt/molmobot-venv/bin/python --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.7.1 torchvision==0.22.1 \
 && uv pip install --python /opt/molmobot-venv/bin/python -r /tmp/requirements-no-torch.txt
# The Positronic server packages carry no Positronic dependency; uvicorn is pinned to the submitted image's version. `olmo.models.model` imports torchmetrics, which
# MolmoBot lists only under its train and eval extras; the pins are its uv.lock's.
COPY --link wire /opt/positronic-packages/wire
COPY --link model_server /opt/positronic-packages/model_server
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/molmobot-venv/bin/python \
      "/opt/positronic-packages/wire[websocket]" "/opt/positronic-packages/model_server[websocket]" \
      torchmetrics==1.9.0 lightning-utilities==0.15.3 uvicorn==0.54.0 \
 && PYTHONPATH=/opt/molmobot/MolmoBot /opt/molmobot-venv/bin/python -c \
      "import torch, olmo.models.molmobot.inference_wrapper; assert torch.__version__ == '2.7.1+cu128', torch.__version__"

FROM python:3.11-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
COPY --link --from=molmobot /usr/local /usr/local
COPY --link --from=molmobot /opt/molmobot /opt/molmobot
COPY --link --from=molmobot /opt/molmobot-venv /opt/molmobot-venv
COPY --link --from=weights hf /opt/hf
COPY --link --from=weights molmobot-ckpt /opt/molmobot-ckpt
COPY --link --from=weights pick-delta /opt/molmobot-pick-delta
# pi0.5: openpi in its own Python, started by hybrid_entry.sh as a subprocess on the loopback.
COPY --link --from=pi05 /root/.local/share/uv/python /root/.local/share/uv/python
COPY --link --from=pi05 /.venv /.venv
COPY --link --from=pi05 /openpi /openpi
COPY --link --from=pi05 /opt/positronic/openpi-data /opt/positronic/openpi-data
COPY --link --from=weights pi05-mix /opt/positronic/checkpoints/pi05_droid_jointpos/0
# Our serving code.
COPY --link --from=serving molmobot_serving /opt/molmobot-serving/molmobot_serving
COPY --link --from=serving hybrid_entry.sh /opt/molmobot-serving/hybrid_entry.sh
COPY --link --from=serving pi05_batched.py /opt/molmobot-serving/pi05_batched.py

# The environment of the submitted image, read from the image itself.
ENV PYTHONPATH=/opt/molmobot/MolmoBot:/opt/molmobot-serving \
    PYTHONUNBUFFERED=1 \
    MOLMOBOT_CHECKPOINT=/opt/molmobot-ckpt \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
# MolmoBot on MolmoSpaces: chunk play (section 3.2 of the write-up) and latency.
ENV MOLMOBOT_MOVE_STEPS=16 \
    MOLMOBOT_ACTION_STRIDE=2 \
    MOLMOBOT_STOP_ON_CLOSE=1 \
    MOLMOBOT_STILL_JOINT_DELTA=0.01 \
    MOLMOBOT_PICK_HOLD_STEPS=1 \
    MOLMOBOT_GRASP_LATCH=robolab \
    MOLMOBOT_MAX_JOINT_SPEED=1.5 \
    MOLMOBOT_FLOW_STEPS=5 \
    MOLMOBOT_TOKEN_TABLE=1 \
    MOLMOBOT_LATENCY_GUARD_SEC=8
# Two models in 24 GB: batch sizes, MolmoBot's memory cap, the pick checkpoint as a difference.
ENV MOLMOBOT_PICK_CHECKPOINT= \
    MOLMOBOT_PICK_DELTA=/opt/molmobot-pick-delta \
    MOLMOBOT_MAX_BATCH=4 \
    MOLMOBOT_PICK_MAX_BATCH=2 \
    MOLMOBOT_GPU_MEMORY_FRACTION=0.57 \
    PI05_MAX_BATCH=4
# Routing to pi0.5 and the grip rules of real sessions.
ENV MOLMOBOT_PI05_WS=ws://127.0.0.1:8011 \
    MOLMOBOT_PI05_ROUTE=robolab,real \
    MOLMOBOT_PI05_HOLD_STEPS=1 \
    MOLMOBOT_GRIP_ROUTE=1 \
    MOLMOBOT_GRIP_FOLLOW=1 \
    MOLMOBOT_PI05_OPEN_DEBOUNCE=2
# Simulated lab scenes (told apart from the real arm by their fixed start pose, section 6.3 of the write-up): pi0.5 plays
# the first 8 steps of each chunk and judges gripper opens on the whole planned chunk; the real arm's step cap is off
# there and the joint-limit clip stays; step sizes are measured from the measured joints. These five switches do not
# apply to real-arm sessions.
ENV MOLMOBOT_PI05_SCOPE=sim_lab \
    MOLMOBOT_PI05_HORIZON=8 \
    MOLMOBOT_SAFE_ACTUAL_REF=1 \
    MOLMOBOT_PI05_DEBOUNCE_FULL=1 \
    MOLMOBOT_SIM_LAB_CAP=clip
# v37g: close a real-arm session's pi0.5 connection when the session ends, as every other session's. A lab scene that
# starts away from its fixed pose reads as a real arm; without this each such session left a connection open. No
# action changes.
ENV MOLMOBOT_PI05_CLOSE_REAL=1

EXPOSE 8000
ENTRYPOINT ["/bin/bash", "/opt/molmobot-serving/hybrid_entry.sh"]
