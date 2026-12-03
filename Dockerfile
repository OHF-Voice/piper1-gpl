FROM python:3.12 AS builder

RUN apt-get update && \
    apt-get install --yes --no-install-recommends \
      build-essential cmake ninja-build git

WORKDIR /app

COPY pyproject.toml setup.py CMakeLists.txt MANIFEST.in README.md COPYING ./
COPY licenses/ ./licenses/
COPY src/piper_tts/ ./src/piper_tts/
COPY src/piper/ ./src/piper/
COPY script/setup script/dev_build script/package ./script/
RUN script/setup --dev
RUN script/dev_build
RUN script/package

# -----------------------------------------------------------------------------

FROM python:3.12-slim

# Extra languages to install, such as "zh" or "zh,ja,th"
ARG lang=

ENV PIP_BREAK_SYSTEM_PACKAGES=1

WORKDIR /app
COPY --from=builder /app/dist/piper_tts-*linux*.whl ./dist/
RUN WHEEL="$(ls ./dist/piper_tts-*linux*.whl)" && \
    EXTRAS="http${lang:+,${lang}}" && \
    pip3 install "${WHEEL}[${EXTRAS}]"

COPY docker/entrypoint.sh /

EXPOSE 5000

ENTRYPOINT ["/entrypoint.sh"]
