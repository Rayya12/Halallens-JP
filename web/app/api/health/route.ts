import { NextResponse } from "next/server";
import { getHealthStatus } from "@/lib/health";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(): Promise<Response> {
  const status = getHealthStatus();
  return NextResponse.json(status, { status: status.ok ? 200 : 503 });
}
