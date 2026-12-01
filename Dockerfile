# Match 3 (RAG) submission image.
#
# MUST be built on the ROCm base image AMD mandates — checked by layer
# identity before the container runs. Same image for every challenge:
# FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0
# It ships torch + PIL only; everything else is added below.
#
# ⚠️ THE TORCH TRAP (official brief): a plain `pip install transformers`
# lets pip resolve the torch dependency and overwrite the base image's
# ROCm torch with a CUDA build (+cu130), which then fails at runtime
# with an error that never mentions torch. Defence, per the brief:
# install everything with --no-deps, list transitive deps explicitly,
# and ASSERT the torch build string after installing.
#
# ⚠️ SHIP WEIGHTS IN THE IMAGE. The container has NO outbound network
# at evaluation time. Test with: docker run --network none ...
# Weights budget: base is ~29.2 GiB of the 60 GiB uncompressed limit,
# leaving ~30 GiB — a 7B-class VL model at bf16 (~15 GiB) fits with
# room to spare. Place the checkpoint at /models (build stage copies it
# in; it is fetched where the network is open, never at eval time).
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

WORKDIR /app

COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --no-deps -r /app/requirements.txt \
 && python3 -c "import torch; v = torch.__version__; \
assert '+rocm' in v, f'TORCH REPLACED BY NON-ROCM BUILD: {v}'; \
print('torch OK:', v)"

# Model weights (fetched at build time on the build host).
# Ship model: Qwen2.5-VL-7B-Instruct (~15 GiB bf16) — text + vision in
# one checkpoint, inside the ~30 GiB weights budget. (The build host's
# uplink measured ~8 MB/s, so the 7B fetch is ~35 min; a 3B variant
# was staged as fallback and remains a one-line ENV swap.)
COPY models/ /models/

COPY agent/ /app/agent/
COPY agent/app.py /app/app.py
COPY agent/server.py /app/server.py

RUN mkdir -p /app/corpus /app/output /app/index /app/run

ENV LLM_BACKEND=torch \
    LLM_MODEL=/models/qwen2.5-vl-7b-instruct \
    MC3_INDEX_DIR=/app/index \
    MC3_OUTPUT_DIR=/app/output \
    MC3_SOCKET=/app/run/match3.sock \
    MC3_CORPUS=/app/corpus

# No service port. The container only has to stay up to be exec'd into.
# The resident server holds the model + index behind a unix socket so
# the per-question processes (fresh python3 /app/app.py each time) do
# not reload the model; app.py falls back to in-process if it is down.
CMD ["sh", "-c", "python3 /app/server.py >> /app/run/server.log 2>&1 & sleep infinity"]
