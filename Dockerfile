# syntax=docker/dockerfile:1

FROM node:24-bookworm-slim AS deps
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci

FROM node:24-bookworm-slim AS builder
WORKDIR /app
COPY --from=deps /app/web/node_modules ./web/node_modules
COPY data ./data
COPY ml/reports ./ml/reports
COPY web ./web

WORKDIR /app/web
ARG NEXT_PUBLIC_GOOGLE_MAPS_KEY
ENV NEXT_PUBLIC_GOOGLE_MAPS_KEY=$NEXT_PUBLIC_GOOGLE_MAPS_KEY
ENV NEXT_TELEMETRY_DISABLED=1
# Kunci Google Maps harus ada saat build. Isinya diatur di Railway > Variables, jangan ditulis di sini.
ARG NEXT_PUBLIC_GOOGLE_MAPS_KEY
RUN npm run build

# Jika MODEL_URL disetel sebagai build variable Railway, unduh model saat build agar startup instan.
ARG MODEL_URL
RUN node scripts/ensure-model.mjs --optional

FROM node:24-bookworm-slim AS runner
WORKDIR /app/web

ENV NODE_ENV=production
ENV NEXT_TELEMETRY_DISABLED=1
ENV PORT=3000
ENV HOSTNAME="0.0.0.0"

RUN groupadd --system --gid 1001 nodejs \
    && useradd --system --uid 1001 --gid nodejs nextjs

# Folder data/ dan ml/reports/ berada di luar web/ (dibaca via ../data dan ../ml/reports).
COPY --from=builder /app/data /app/data
COPY --from=builder /app/ml/reports /app/ml/reports

COPY --from=builder --chown=nextjs:nodejs /app/web/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/web/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/web/.next/static ./.next/static
COPY --from=builder --chown=nextjs:nodejs /app/web/models ./models
COPY --from=builder --chown=nextjs:nodejs /app/web/scripts ./scripts

# Next.js file tracing melewatkan shared library native (libonnxruntime.so.1 & libvips); salin penuh untuk Linux.
COPY --from=builder --chown=nextjs:nodejs /app/web/node_modules/onnxruntime-node/bin ./node_modules/onnxruntime-node/bin
RUN rm -rf ./node_modules/onnxruntime-node/bin/*/win32 ./node_modules/onnxruntime-node/bin/*/darwin
COPY --from=builder --chown=nextjs:nodejs /app/web/node_modules/@img ./node_modules/@img

USER nextjs
EXPOSE 3000

CMD ["node", "scripts/start-standalone.mjs"]
