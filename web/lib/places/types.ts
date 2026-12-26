/**
 * certified = mereknya punya sertifikat halal (lihat certified.ts),
 * claimed   = ada yang menyebut halal, tetapi belum terbukti bersertifikat,
 * unknown   = tidak ada data (tidak boleh ditampilkan sebagai halal).
 */
export type HalalLevel = "certified" | "claimed" | "unknown";

export type PlacesSource = "google" | "osm";

export interface HalalInfo {
  level: HalalLevel;
  /** Penjelasan yang dibaca pengguna: dari mana status ini berasal. */
  note: string;
  sourceName: string | null;
  sourceUrl: string | null;
}

export interface Place {
  id: string;
  name: string;
  lat: number;
  lon: number;
  halal: HalalInfo;
  address: string | null;
  openingHours: string | null;
  googleMapsUrl: string | null;
}

export interface PlacesResponse {
  places: Place[];
  source: PlacesSource;
  /** Diisi kalau Google gagal dan data OpenStreetMap dipakai sebagai gantinya. */
  notice?: string;
}

export interface LatLon {
  lat: number;
  lon: number;
}
