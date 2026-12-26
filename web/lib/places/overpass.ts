import { halalInfo, inIndonesia, statesNotHalal } from "./certified";
import type { Place } from "./types";

const JAPANESE_CUISINES = new Set([
  "japanese",
  "sushi",
  "ramen",
  "udon",
  "soba",
  "tempura",
  "tonkatsu",
  "yakitori",
  "yakiniku",
  "okonomiyaki",
  "takoyaki",
  "teppanyaki",
  "donburi",
  "gyudon",
  "izakaya",
  "kaiseki",
  "shabu-shabu",
  "sukiyaki",
  "katsu",
  "bento",
  "gyoza",
  "onigiri",
  "japanese_curry",
]);

/** Banyak restoran tidak mengisi cuisine, jadi nama juga dicocokkan. */
const NAME_PATTERN =
  "ramen|sushi|udon|tempura|yakiniku|yakitori|okonomiyaki|takoyaki|donburi|gyudon|katsu|bento|izakaya|teppanyaki|shabu|sukiyaki|japanese|jepang|gyoza|onigiri|teriyaki|karaage|yoshinoya|hokben|hoka hoka|gokana|raa cha|marugame|ichibanya|tokyo belly|zundo|kintan|ラーメン|らーめん|寿司|鮨|うどん|天ぷら|焼肉|焼鳥|お好み焼き|たこ焼き|和牛|和食|日本料理";
export const JAPANESE_NAME = new RegExp(NAME_PATTERN, "i");

interface OverpassElement {
  type: string;
  id: number;
  lat?: number;
  lon?: number;
  center?: { lat: number; lon: number };
  tags?: Record<string, string>;
}

export interface OverpassResult {
  elements?: OverpassElement[];
  remark?: string;
}

export function buildQuery(lat: number, lon: number, radiusM: number): string {
  const eatery = '["amenity"~"^(restaurant|fast_food|cafe|food_court)$"]';
  const around = `(around:${radiusM},${lat},${lon})`;
  const cuisine = [...JAPANESE_CUISINES].join("|");
  const lines = [
    "[out:json][timeout:20];",
    "(",
    `nwr${eatery}["cuisine"~"${cuisine}",i]${around};`,
    `nwr${eatery}["name"~"${NAME_PATTERN}",i]${around};`,
  ];
  if (!inIndonesia({ lat, lon })) {
    lines.push(
      `nwr${eatery}["diet:halal"~"^(only|yes)$"]${around};`,
      `nwr${eatery}["name"~"halal|ハラール|ハラル",i]${around};`,
    );
  }
  lines.push(");", "out center tags 1000;");
  return lines.join("\n");
}

export function isJapanese(cuisine: string[], name: string): boolean {
  return cuisine.some((item) => JAPANESE_CUISINES.has(item)) || JAPANESE_NAME.test(name);
}

function formatAddress(tags: Record<string, string>): string | null {
  if (tags["addr:full"]) return tags["addr:full"];
  const street = [tags["addr:street"], tags["addr:housenumber"]].filter(Boolean).join(" ");
  const parts = [street, tags["addr:suburb"], tags["addr:city"]].filter(Boolean);
  return parts.length > 0 ? parts.join(", ") : null;
}

export function parsePlaces(result: OverpassResult): Place[] {
  const places: Place[] = [];
  for (const element of result.elements ?? []) {
    const tags = element.tags ?? {};
    const lat = element.lat ?? element.center?.lat;
    const lon = element.lon ?? element.center?.lon;
    if (lat === undefined || lon === undefined || tags["diet:halal"] === "no") continue;

    const name = tags["name:id"] ?? tags["name:en"] ?? tags.name ?? "Restoran tanpa nama";
    const cuisine = (tags.cuisine ?? "")
      .split(";")
      .map((item) => item.trim().toLowerCase())
      .filter(Boolean);
    if (!isJapanese(cuisine, `${name} ${tags.name ?? ""}`)) continue;
    if (statesNotHalal(name)) continue;
    places.push({
      id: `${element.type}/${element.id}`,
      name,
      lat,
      lon,
      halal: halalInfo(name, { lat, lon }, tags["diet:halal"]),
      address: formatAddress(tags),
      openingHours: tags.opening_hours ?? null,
      googleMapsUrl: null,
    });
  }
  return places;
}
