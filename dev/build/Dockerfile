# ====================
# --- Build Assets ---
# ====================
FROM node:20-bullseye-slim AS assets

RUN apt-get update && apt-get install -y \
    g++ make cmake python3 git \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /wiki

COPY ./client ./client
COPY ./dev ./dev
COPY ./patches ./patches
COPY ./package.json ./package.json
COPY ./.babelrc ./.babelrc
COPY ./.eslintignore ./.eslintignore
COPY ./.eslintrc.yml ./.eslintrc.yml

# Enable Yarn 1 via Corepack on Node 20
RUN corepack enable && corepack prepare yarn@1.22.22 --activate

RUN yarn cache clean
RUN yarn --frozen-lockfile --non-interactive
RUN yarn build
RUN rm -rf /wiki/node_modules
RUN yarn --production --frozen-lockfile --non-interactive
RUN yarn patch-package

# ===============
# --- Release ---
# ===============
FROM node:20-bullseye-slim
LABEL maintainer="requarks.io"

RUN apt-get update && apt-get install -y \
    bash curl git openssh-client gnupg sqlite3 \
  && rm -rf /var/lib/apt/lists/* && \
  mkdir -p /wiki && \
  mkdir -p /logs && \
  mkdir -p /wiki/data/content && \
  chown -R node:node /wiki /logs

WORKDIR /wiki

COPY --chown=node:node --from=assets /wiki/assets ./assets
COPY --chown=node:node --from=assets /wiki/node_modules ./node_modules
COPY --chown=node:node ./server ./server
COPY --chown=node:node --from=assets /wiki/server/views ./server/views
COPY --chown=node:node ./dev/build/config.yml ./config.yml
COPY --chown=node:node ./package.json ./package.json
COPY --chown=node:node ./LICENSE ./LICENSE

USER node

VOLUME ["/wiki/data/content"]

EXPOSE 3000
EXPOSE 3443

# HEALTHCHECK --interval=30s --timeout=30s --start-period=30s --retries=3 CMD curl -f http://localhost:3000/healthz

CMD ["node", "server"]
