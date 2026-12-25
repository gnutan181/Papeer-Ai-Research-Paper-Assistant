# syntax=docker/dockerfile:1.7
# Web UI image: Next.js's standalone server, without development packages.
#
#   docker build -t papeer-web frontend
#
# PAPEER_API_URL is where the UI forwards /api/*. Next.js fixes it at build
# time. The default is the api service of compose.prod.yaml.

FROM node:22-bookworm-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY . .
ARG PAPEER_API_URL=http://api:8000
ENV NEXT_OUTPUT=standalone NEXT_TELEMETRY_DISABLED=1 PAPEER_API_URL=${PAPEER_API_URL}
RUN npm run build

FROM node:22-bookworm-slim
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 HOSTNAME=0.0.0.0 PORT=3000
WORKDIR /app
COPY --from=build --chown=node:node /app/.next/standalone ./
COPY --from=build --chown=node:node /app/.next/static ./.next/static
USER node
EXPOSE 3000
CMD ["node", "server.js"]
