import { NextResponse } from "next/server";
import { z } from "zod";
import { searchGoogle } from "@/lib/places/google";
import { buildQuery, parsePlaces, type OverpassResult } from "@/lib/places/overpass";
import type { Place, PlacesResponse } from "@/lib/places/types";

export const runtime = "nodejs";

const paramsSchema = z.object({
  lat: z.coerce.number().min(-90).max(90),
  lon: z.coerce.number().min(-180).max(180),
  radius: z.coerce.number().int().min(500).max(20_000),
  source: z.enum(["auto", "osm"]).default("auto"),
});

// Server Overpass publik. Bisa diganti lewat env OVERPASS_URL (pisahkan dengan koma).
const DEFAULT_ENDPOINTS = [
  "https://overpass.private.coffee/api/interpreter",
  "https://ovp.dresel.systems/api/interpreter",
];
const USER_AGENT = "HalalLens-JP/0.1 (+https://github.com/Rayya12/Halallens-JP)";
const TIMEOUT_MS = 25_000;
const CACHE_TTL_MS = 10 * 60 * 1000;
const CACHE_MAX = 100;

const cache = new Map<string, { expires: number; places: Place[] }>();

function endpoints(): string[] {
  const custom = (process.env.OVERPASS_URL ?? "")
    .split(",")
    .map((url) => url.trim())
    .filter(Boolean);
  return custom.length > 0 ? custom : DEFAULT_ENDPOINTS;
}

async function queryOverpass(query: string): Promise<Place[]> {
  let lastError: unknown = null;
  for (const url of endpoints()) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/x-www-form-urlencoded",
          "User-Agent": USER_AGENT,
        },
        body: new URLSearchParams({ data: query }).toString(),
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as OverpassResult;
      // Overpass membalas 200 dengan "remark" saat query gagal atau kehabisan waktu.
      if (data.remark?.includes("error")) throw new Error(data.remark);
      return parsePlaces(data);
    } catch (error) {
      console.error(`[api/places] ${url}:`, error);
      lastError = error;
    }
  }
  throw lastError ?? new Error("Tidak ada server Overpass yang diatur.");
}

export async function GET(request: Request): Promise<Response> {
  const search = new URL(request.url).searchParams;
  const parsed = paramsSchema.safeParse({
    lat: search.get("lat") ?? undefined,
    lon: search.get("lon") ?? undefined,
    radius: search.get("radius") ?? undefined,
    source: search.get("source") ?? undefined,
  });
  if (!parsed.success) {
    return NextResponse.json({ error: "Lokasi atau jarak tidak valid." }, { status: 400 });
  }

  // Dibulatkan ke ±100 m: cache lebih sering terpakai dan posisi persis pengguna tidak dikirim keluar.
  const lat = Number(parsed.data.lat.toFixed(3));
  const lon = Number(parsed.data.lon.toFixed(3));
  const { radius, source } = parsed.data;

  // Hasil Google tidak disimpan di cache: ketentuan Places API melarangnya.
  const googleKey = process.env.NEXT_PUBLIC_GOOGLE_MAPS_KEY?.trim();
  let notice: string | undefined;
  if (googleKey && source === "auto") {
    try {
      const places = await searchGoogle({ lat, lon }, radius, googleKey);
      return NextResponse.json({ places, source: "google" } satisfies PlacesResponse);
    } catch (error) {
      console.error("[api/places] Google:", error);
      notice = "Data Google tidak bisa dipakai saat ini, mungkin jatah hariannya habis. Peta memakai OpenStreetMap, jadi restorannya lebih sedikit.";
    }
  }

  const key = `${lat},${lon},${radius}`;

  const cached = cache.get(key);
  if (cached && cached.expires > Date.now()) {
    return NextResponse.json({ places: cached.places, source: "osm", notice } satisfies PlacesResponse);
  }

  try {
    const places = await queryOverpass(buildQuery(lat, lon, radius));
    if (cache.size >= CACHE_MAX) {
      const oldest = cache.keys().next().value;
      if (oldest !== undefined) cache.delete(oldest);
    }
    cache.set(key, { expires: Date.now() + CACHE_TTL_MS, places });
    return NextResponse.json({ places, source: "osm", notice } satisfies PlacesResponse);
  } catch {
    return NextResponse.json(
      { error: "Server data peta sedang sibuk atau tidak bisa dihubungi. Coba lagi sebentar." },
      { status: 502 },
    );
  }
}
