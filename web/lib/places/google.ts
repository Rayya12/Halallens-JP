import { halalInfo, inIndonesia, statesNotHalal } from "./certified";
import { distanceMeters } from "./geo";
import { JAPANESE_NAME } from "./overpass";
import type { LatLon, Place } from "./types";

const ENDPOINT = "https://places.googleapis.com/v1/places:searchText";
const FIELDS = [
  "nextPageToken",
  "places.id",
  "places.displayName",
  "places.location",
  "places.formattedAddress",
  "places.types",
  "places.businessStatus",
  "places.googleMapsUri",
].join(",");
/** Google memberi paling banyak 60 hasil: 3 halaman berisi 20. */
const MAX_PAGES = 3;
const TIMEOUT_MS = 10_000;
const JAPANESE_TYPES = new Set(["japanese_restaurant", "sushi_restaurant", "ramen_restaurant"]);

interface GooglePlace {
  id: string;
  displayName?: { text?: string };
  location?: { latitude: number; longitude: number };
  formattedAddress?: string;
  types?: string[];
  businessStatus?: string;
  googleMapsUri?: string;
}

interface GoogleResult {
  places?: GooglePlace[];
  nextPageToken?: string;
}

/** Text Search hanya menerima persegi; hasil di luar lingkaran dibuang di parseGoogle. */
export function boundingBox({ lat, lon }: LatLon, radiusM: number) {
  const dLat = radiusM / 111_320;
  const dLon = dLat / Math.max(0.01, Math.cos((lat * Math.PI) / 180));
  return {
    low: { latitude: Math.max(-90, lat - dLat), longitude: Math.max(-180, lon - dLon) },
    high: { latitude: Math.min(90, lat + dLat), longitude: Math.min(180, lon + dLon) },
  };
}

export function parseGoogle(items: GooglePlace[], center: LatLon, radiusM: number): Place[] {
  const places = new Map<string, Place>();
  for (const item of items) {
    const name = item.displayName?.text;
    if (!name || !item.location) continue;
    if (item.businessStatus && item.businessStatus !== "OPERATIONAL") continue;
    const point = { lat: item.location.latitude, lon: item.location.longitude };
    if (distanceMeters(center, point) > radiusM) continue;
    // Google kadang menyelipkan restoran lain di hasil pencarian.
    if (!item.types?.some((type) => JAPANESE_TYPES.has(type)) && !JAPANESE_NAME.test(name)) continue;
    if (statesNotHalal(name)) continue;
    places.set(item.id, {
      id: item.id,
      name,
      ...point,
      halal: halalInfo(name, point),
      address: item.formattedAddress ?? null,
      openingHours: null,
      googleMapsUrl: item.googleMapsUri ?? null,
    });
  }
  return [...places.values()];
}

async function queryTextSearch(
  center: LatLon,
  radiusM: number,
  key: string,
  textQuery: string,
  languageCode: string,
): Promise<Place[]> {
  const items: GooglePlace[] = [];
  let pageToken: string | undefined;
  for (let page = 0; page < MAX_PAGES; page += 1) {
    try {
      const res = await fetch(ENDPOINT, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Goog-Api-Key": key,
          "X-Goog-FieldMask": FIELDS,
        },
        body: JSON.stringify({
          textQuery,
          languageCode,
          pageSize: 20,
          locationRestriction: { rectangle: boundingBox(center, radiusM) },
          ...(pageToken ? { pageToken } : {}),
        }),
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);
      const data = (await res.json()) as GoogleResult;
      items.push(...(data.places ?? []));
      pageToken = data.nextPageToken;
    } catch (error) {
      // Halaman berikutnya boleh gagal; halaman pertama tidak.
      if (page === 0) throw error;
      console.error("[api/places] halaman Google berikutnya gagal:", error);
      break;
    }
    if (!pageToken) break;
  }
  return parseGoogle(items, center, radiusM);
}

export async function searchGoogle(center: LatLon, radiusM: number, key: string): Promise<Place[]> {
  if (inIndonesia(center)) {
    return queryTextSearch(center, radiusM, key, "restoran makanan Jepang", "id");
  }
  const halalPlaces = await queryTextSearch(center, radiusM, key, "halal japanese restaurant", "en");
  if (halalPlaces.length > 0) {
    return halalPlaces;
  }
  return queryTextSearch(center, radiusM, key, "japanese restaurant", "en");
}
