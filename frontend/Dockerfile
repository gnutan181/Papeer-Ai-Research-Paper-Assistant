# syntax=docker/dockerfile:1.7
# Web UI image: Next.js's standalone server, without dev dependencies.
#
#   docker build -t papeer-web frontend
#
# PAPEER_API_URL is where /api/* is forwarded. Next.js fixes it at build time.
# Compose uses the api container; in AWS the load balancer sends /api/* to the
# API before it reaches this server, so the value there only matters as a
# fallback.

ARG NODE_VERSION=22

FROM node:${NODE_VERSION}-bookworm-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY . .
ARG PAPEER_API_URL=http://api:8000
ENV NEXT_OUTPUT=standalone \
    NEXT_TELEMETRY_DISABLED=1 \
    PAPEER_API_URL=${PAPEER_API_URL}
RUN npm run build

FROM node:${NODE_VERSION}-bookworm-slim AS web
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000
WORKDIR /app
COPY --from=build --chown=node:node /app/.next/standalone ./
COPY --from=build --chown=node:node /app/.next/static ./.next/static
USER node
EXPOSE 3000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["node", "-e", "fetch('http://127.0.0.1:3000/').then(r=>process.exit(r.ok?0:1),()=>process.exit(1))"]
CMD ["node", "server.js"]
