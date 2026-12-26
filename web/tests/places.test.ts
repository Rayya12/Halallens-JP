import { afterEach, describe, expect, it, vi } from "vitest";
import { GET } from "@/app/api/places/route";
import { bpjphSearchUrl, halalCheckLink, halalInfo, inIndonesia, statesNotHalal } from "@/lib/places/certified";
import { distanceMeters, formatDistance } from "@/lib/places/geo";
import { boundingBox, parseGoogle } from "@/lib/places/google";
import { buildQuery, isJapanese, parsePlaces } from "@/lib/places/overpass";

const node = (id: number, tags: Record<string, string>) => ({ type: "node", id, lat: 35.7, lon: 139.7, tags });

function request(query: string): Request {
  return new Request(`http://localhost/api/places?${query}`);
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("parsePlaces", () => {
  it("membuang yang bukan masakan Jepang dan yang jelas tidak halal", () => {
    const places = parsePlaces({
      elements: [
        node(1, { name: "A", "diet:halal": "only", cuisine: "ramen" }),
        node(2, { name: "B", "diet:halal": "yes", cuisine: "indian" }),
        node(3, { name: "C", "diet:halal": "no", cuisine: "sushi" }),
        node(4, { name: "D", "diet:halal": "yes", cuisine: "asian;japanese" }),
      ],
    });
    expect(places.map((p) => [p.name, p.halal.level])).toEqual([["A", "claimed"], ["D", "claimed"]]);
  });

  it("tidak pernah menganggap restoran tanpa label sebagai halal", () => {
    const places = parsePlaces({
      elements: [
        node(1, { name: "Sushi X", cuisine: "sushi" }),
        node(2, { name: "Sushi Y", cuisine: "sushi", "diet:halal": "limited" }),
      ],
    });
    expect(places.map((p) => p.halal.level)).toEqual(["unknown", "unknown"]);
  });

  it("memakai titik tengah untuk bangunan (way) dan melewati elemen tanpa koordinat", () => {
    const tags = { name: "W", "diet:halal": "yes", cuisine: "sushi" };
    const places = parsePlaces({
      elements: [
        { type: "way", id: 1, center: { lat: 1, lon: 2 }, tags },
        { type: "way", id: 2, tags },
      ],
    });
    expect(places).toHaveLength(1);
    expect(places[0]).toMatchObject({ id: "way/1", lat: 1, lon: 2 });
  });
});

describe("isJapanese", () => {
  it("mengenali dari cuisine atau nama", () => {
    expect(isJapanese(["asian", "udon"], "X")).toBe(true);
    expect(isJapanese(["noodle"], "Ramen Contoh")).toBe(true);
    expect(isJapanese([], "ハラールラーメン 本店")).toBe(true);
    expect(isJapanese([], "和牛ダイニング")).toBe(true);
    expect(isJapanese([], "Kebab House")).toBe(false);
  });
});

describe("buildQuery", () => {
  it("menyertakan filter diet:halal dan kata ハラール di luar Indonesia", () => {
    const queryJp = buildQuery(35.712, 139.799, 3000);
    expect(queryJp).toContain('["diet:halal"~"^(only|yes)$"]');
    expect(queryJp).toContain("ハラール|ハラル");

    const queryId = buildQuery(-6.967, 107.635, 3000);
    expect(queryId).not.toContain('["diet:halal"~"^(only|yes)$"]');
  });
});

describe("geo", () => {
  it("menghitung dan menulis jarak", () => {
    const d = distanceMeters({ lat: 0, lon: 0 }, { lat: 0, lon: 1 });
    expect(d).toBeGreaterThan(111_000);
    expect(d).toBeLessThan(111_400);
    expect(formatDistance(234)).toBe("230 m");
    expect(formatDistance(1540)).toBe("1,5 km");
  });
});

describe("GET /api/places", () => {
  it("menolak parameter yang kosong atau di luar batas", async () => {
    expect((await GET(request("lat=1&lon=2"))).status).toBe(400);
    expect((await GET(request("lat=95&lon=2&radius=1000"))).status).toBe(400);
    expect((await GET(request("lat=1&lon=2&radius=900000"))).status).toBe(400);
  });

  it("membulatkan lokasi, mencoba server cadangan, lalu memakai cache", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response("sibuk", { status: 504 }))
      .mockResolvedValueOnce(
        Response.json({ elements: [node(1, { name: "A", "diet:halal": "only", cuisine: "ramen" })] }),
      );
    vi.stubGlobal("fetch", fetchMock);

    const res = await GET(request("lat=35.712345&lon=139.798765&radius=3000"));
    expect(res.status).toBe(200);
    expect(((await res.json()) as { places: unknown[] }).places).toHaveLength(1);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const body = String((fetchMock.mock.calls[1][1] as RequestInit).body);
    expect(new URLSearchParams(body).get("data")).toBe(buildQuery(35.712, 139.799, 3000));

    await GET(request("lat=35.7121&lon=139.7989&radius=3000"));
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("tidak menyamarkan kegagalan server sebagai hasil kosong", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => Response.json({ elements: [], remark: "runtime error: Query timed out" })),
    );
    expect((await GET(request("lat=10&lon=10&radius=3000"))).status).toBe(502);
  });
});

const BANDUNG = { lat: -6.9667, lon: 107.6352 };

describe("halalInfo", () => {
  it("mengenali merek bersertifikat hanya di Indonesia", () => {
    expect(halalInfo("HokBen Buah Batu", BANDUNG).level).toBe("certified");
    expect(halalInfo("Yoshinoya", { lat: 35.7, lon: 139.7 }).level).toBe("unknown");
    expect(inIndonesia({ lat: 1.3, lon: 103.8 })).toBe(false); // Singapura
    expect(inIndonesia({ lat: 3.14, lon: 101.69 })).toBe(false); // Kuala Lumpur
    expect(inIndonesia({ lat: 3.59, lon: 98.67 })).toBe(true); // Medan
  });

  it("tidak menganggap nama yang mirip sebagai merek bersertifikat", () => {
    for (const name of ["Ramen Ya Kita", "Ichiban Ramen", "Sushi Stop, Bojongsoang", "Mayasi Ramen"]) {
      expect(halalInfo(name, BANDUNG).level).toBe("unknown");
    }
    expect(halalInfo("Halal Ramen", BANDUNG).level).toBe("claimed");
  });

  it("mengenali label halal Latin maupun katakana Jepang dan menolak non-halal", () => {
    const tokyo = { lat: 35.7, lon: 139.7 };
    expect(halalInfo("Halal Ramen", BANDUNG).level).toBe("claimed");
    expect(halalInfo("ハラールラーメン 本店", tokyo).level).toBe("claimed");
    expect(halalInfo("ハラル焼肉", tokyo).level).toBe("claimed");
    expect(statesNotHalal("非ハラールラーメン")).toBe(true);
    expect(halalInfo("非ハラールラーメン", tokyo).level).toBe("unknown");
  });

  it("mencari di BPJPH tanpa nama cabang dan memakai pencarian info halal di luar Indonesia", () => {
    expect(bpjphSearchUrl("Ichiyo Ramen - Buah Batu")).toMatch(/produsen=Ichiyo\+Ramen$/);
    expect(halalCheckLink("Ichiyo Ramen - Buah Batu", BANDUNG)).toEqual({
      label: "Cek di BPJPH",
      url: "https://bpjph.halal.go.id/cari/sertifikat?produsen=Ichiyo+Ramen",
    });
    const tokyoCheck = halalCheckLink("Naritaya Halal Ramen - Asakusa", { lat: 35.71, lon: 139.79 });
    expect(tokyoCheck.label).toBe("Cari info halal");
    expect(tokyoCheck.url).toContain("google.com/search");
    expect(tokyoCheck.url).toContain("Naritaya+Halal+Ramen");
  });
});

describe("Google Places", () => {
  const item = (id: string, name: string, extra = {}) => ({
    id,
    displayName: { text: name },
    location: { latitude: BANDUNG.lat, longitude: BANDUNG.lon },
    types: ["restaurant"],
    ...extra,
  });

  it("membuang yang tutup, di luar lingkaran, bukan Jepang, dan non-halal", () => {
    const { high } = boundingBox(BANDUNG, 5000);
    const places = parseGoogle(
      [
        item("1", "Mayasi Ramen"),
        item("1", "Mayasi Ramen"),
        item("2", "Warung X", { types: ["japanese_restaurant"] }),
        item("3", "Lowcal Dessert"),
        item("4", "Ramen Tutup", { businessStatus: "CLOSED_PERMANENTLY" }),
        item("5", "Ramen Sudut", { location: high }),
        item("6", "Ramen Babi"),
      ],
      BANDUNG,
      5000,
    );
    expect(places.map((p) => p.id)).toEqual(["1", "2"]);
  });

  it("mengambil halaman berikutnya dan tidak menyimpan cache", async () => {
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_MAPS_KEY", "kunci");
    const fetchMock = vi.fn(async (_url: string, init: RequestInit) =>
      Response.json(
        String(init.body).includes("pageToken")
          ? { places: [item("b", "Sushi B")] }
          : { places: [item("a", "Sushi A")], nextPageToken: "t" },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);
    const query = `lat=${BANDUNG.lat}&lon=${BANDUNG.lon}&radius=5000`;
    const data = (await (await GET(request(query))).json()) as { places: unknown[]; source: string };
    expect(data.source).toBe("google");
    expect(data.places).toHaveLength(2);
    await GET(request(query));
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it("memakai OpenStreetMap dan memberi tahu saat Google gagal", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_MAPS_KEY", "kunci");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.includes("googleapis")
          ? new Response("kuota habis", { status: 429 })
          : Response.json({ elements: [node(1, { name: "Ramen Z" })] }),
      ),
    );
    const data = (await (await GET(request("lat=20&lon=20&radius=5000"))).json()) as Record<string, unknown>;
    expect(data.source).toBe("osm");
    expect(data.notice).toBeTruthy();
    expect(data.places).toHaveLength(1);
  });

  it("mencari restoran halal Jepang di luar Indonesia dan fallback ke restoran Jepang jika kosong", async () => {
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_MAPS_KEY", "kunci");
    const tokyo = { lat: 35.71, lon: 139.79 };
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init: RequestInit) => {
        const parsed = JSON.parse(String(init.body)) as { textQuery: string };
        calls.push(parsed.textQuery);
        if (calls.length === 1) {
          return Response.json({
            places: [
              {
                id: "jp-1",
                displayName: { text: "ハラールラーメン 本店" },
                location: { latitude: tokyo.lat, longitude: tokyo.lon },
                types: ["ramen_restaurant"],
              },
            ],
          });
        }
        return Response.json({ places: [] });
      }),
    );

    const hit = (await (await GET(request(`lat=${tokyo.lat}&lon=${tokyo.lon}&radius=5000`))).json()) as {
      places: { name: string; halal: { level: string } }[];
    };
    expect(calls[0]).toBe("halal japanese restaurant");
    expect(hit.places).toHaveLength(1);
    expect(hit.places[0].halal.level).toBe("claimed");

    calls.length = 0;
    const osaka = { lat: 34.69, lon: 135.5 };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init: RequestInit) => {
        const parsed = JSON.parse(String(init.body)) as { textQuery: string };
        calls.push(parsed.textQuery);
        if (parsed.textQuery === "halal japanese restaurant") {
          return Response.json({ places: [] });
        }
        return Response.json({
          places: [
            {
              id: "osaka-1",
              displayName: { text: "Sushi Contoh" },
              location: { latitude: osaka.lat, longitude: osaka.lon },
              types: ["sushi_restaurant"],
            },
          ],
        });
      }),
    );

    const fallback = (await (await GET(request(`lat=${osaka.lat}&lon=${osaka.lon}&radius=5000`))).json()) as {
      places: { name: string; halal: { level: string } }[];
    };
    expect(calls).toEqual(["halal japanese restaurant", "japanese restaurant"]);
    expect(fallback.places).toHaveLength(1);
    expect(fallback.places[0].halal.level).toBe("unknown");
  });
});
