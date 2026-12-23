import fs from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";
import { resolveReportsDir } from "@/lib/evaluation/loadReports";

export const runtime = "nodejs";

const SAFE_FILENAME_RE = /^[a-zA-Z0-9_.-]+\.(png|jpg|jpeg|webp)$/i;
const ALLOWED_FOLDERS = new Set(["charts", "qualitative"]);

export async function GET(request: Request): Promise<Response> {
  const url = new URL(request.url);
  const folder = url.searchParams.get("folder") ?? "";
  const file = url.searchParams.get("file") ?? "";

  if (!ALLOWED_FOLDERS.has(folder) || !SAFE_FILENAME_RE.test(file) || path.basename(file) !== file) {
    return NextResponse.json({ error: "Aset evaluasi tidak valid." }, { status: 400 });
  }

  const baseDir = path.resolve(resolveReportsDir(), folder);
  const targetPath = path.resolve(baseDir, file);
  if (
    !targetPath.startsWith(baseDir + path.sep) ||
    !fs.existsSync(/*turbopackIgnore: true*/ targetPath)
  ) {
    return NextResponse.json({ error: "Aset tidak ditemukan." }, { status: 404 });
  }

  const bytes = fs.readFileSync(/*turbopackIgnore: true*/ targetPath);
  const ext = path.extname(file).toLowerCase();
  const contentType = ext === ".png" ? "image/png" : ext === ".webp" ? "image/webp" : "image/jpeg";

  return new Response(bytes, {
    status: 200,
    headers: {
      "Content-Type": contentType,
      "Cache-Control": "no-store",
    },
  });
}
