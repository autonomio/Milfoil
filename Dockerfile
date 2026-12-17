ARG PYTHON_VERSION=3.13.18
FROM node:22-bookworm-slim AS providers
ARG CODEX_VERSION=0.177.4
ARG CLAUDE_VERSION=2.1.346
RUN npm install --global --include=optional @openai/codex@${CODEX_VERSION} @anthropic-ai/claude-code@${CLAUDE_VERSION} \
    && codex --version && claude --version

FROM python:${PYTHON_VERSION}-slim-bookworm AS wheel
RUN apt-get update && apt-get install -y --no-install-recommends rustc gcc libc6-dev
WORKDIR /src
COPY pyproject.toml setup.py README.md codex_world.py ./
COPY kernelplan/ kernelplan/
COPY formalgen/ formalgen/
COPY examples/experiments/ examples/experiments/
COPY milfoil/ milfoil/
RUN python -m pip wheel --no-deps -w /wheels .

FROM python:${PYTHON_VERSION}-slim-bookworm
COPY --from=providers /usr/local/bin/node /usr/local/bin/node
COPY --from=providers /usr/local/lib/node_modules/@openai /usr/local/lib/node_modules/@openai
COPY --from=providers /usr/local/lib/node_modules/@anthropic-ai /usr/local/lib/node_modules/@anthropic-ai
RUN ln -s /usr/local/lib/node_modules/@openai/codex/bin/codex.js /usr/local/bin/codex \
    && ln -s /usr/local/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe /usr/local/bin/claude
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 milfoil && useradd --no-create-home --uid 10001 --gid milfoil milfoil \
    && install -d -o milfoil -g milfoil -m 0700 /data
WORKDIR /app
COPY pyproject.toml constraints.txt ./
RUN python -c "import tomllib; p=tomllib.load(open('pyproject.toml','rb'))['project']; print(*p['dependencies'],*p['optional-dependencies']['solvers'],sep='\n')" > requirements.txt \
    && pip install --no-cache-dir -c constraints.txt -r requirements.txt
COPY --from=wheel /src/milfoil/web/ milfoil/web/
COPY --from=wheel /wheels/ /wheels/
RUN pip install --no-cache-dir --no-deps /wheels/*.whl
WORKDIR /tmp
ENV HOME=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
USER milfoil
RUN codex --version && claude --version && python -c "import milfoil.hosted; from formalgen.numerics import BACKEND; assert BACKEND['backend'] == 'rust'"
EXPOSE 8766
CMD ["python", "-m", "milfoil.hosted"]
