FROM node:22-bookworm-slim AS providers
RUN npm install --global --include=optional @openai/codex@0.177.4 @anthropic-ai/claude-code@2.1.346 \
    && codex --version && claude --version

FROM python:3.13-slim-bookworm AS wheel
RUN apt-get update && apt-get install -y --no-install-recommends rustc gcc libc6-dev
WORKDIR /src
COPY pyproject.toml setup.py README.md codex_world.py ./
COPY kernelplan/ kernelplan/
COPY formalgen/ formalgen/
COPY examples/experiments/ examples/experiments/
COPY milfoil/ milfoil/
RUN python -m pip wheel --no-deps -w /wheels .

FROM python:3.13-slim-bookworm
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
COPY pyproject.toml ./
RUN python -c "import tomllib; p=tomllib.load(open('pyproject.toml','rb'))['project']; print(*p['dependencies'],*p['optional-dependencies']['solvers'],sep='\n')" > requirements.txt \
    && pip install --no-cache-dir -r requirements.txt
COPY --from=wheel /src/milfoil/web/ milfoil/web/
COPY --from=wheel /wheels/ /wheels/
RUN pip install --no-cache-dir --no-deps /wheels/*.whl
WORKDIR /tmp
ENV HOME=/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
USER milfoil
RUN codex --version && claude --version && python -c "import milfoil.hosted; from formalgen.numerics import BACKEND; assert BACKEND['backend'] == 'rust'"
EXPOSE 8766
CMD ["python", "-m", "milfoil.hosted"]
