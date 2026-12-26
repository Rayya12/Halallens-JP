import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { ensureModel } from "./ensure-model.mjs";

async function main() {
  const allowMissing = process.env.ALLOW_MISSING_MODEL === "true";
  await ensureModel({ optional: allowMissing });

  const serverPath = path.resolve(process.cwd(), "server.js");
  if (!fs.existsSync(serverPath)) {
    throw new Error(`Entrypoint Next.js standalone tidak ditemukan: ${serverPath}`);
  }

  const child = spawn(process.execPath, [serverPath], {
    stdio: "inherit",
    env: process.env,
  });

  const forwardSignal = (/** @type {NodeJS.Signals} */ signal) => {
    if (!child.killed) {
      child.kill(signal);
    }
  };

  process.on("SIGTERM", () => forwardSignal("SIGTERM"));
  process.on("SIGINT", () => forwardSignal("SIGINT"));

  child.on("exit", (code, signal) => {
    if (signal) {
      process.kill(process.pid, signal);
      return;
    }
    process.exit(code ?? 0);
  });
}

main().catch((err) => {
  console.error(`[HalalLens] Gagal memulai server: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
