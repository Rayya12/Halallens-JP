"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { halalCheckLink } from "@/lib/places/certified";
import { directionsUrl, distanceMeters, formatDistance } from "@/lib/places/geo";
import type { LatLon, Place, PlacesResponse, PlacesSource } from "@/lib/places/types";
import { GooglePlacesMap } from "./GooglePlacesMap";
import { HALAL_META, HALAL_ORDER } from "./halalMeta";
import { PlacesMap } from "./PlacesMap";

const RADII = [1000, 3000, 5000, 10_000, 20_000];
const DEFAULT_RADIUS = 5000;
/** Tanpa kunci ini peta memakai OpenStreetMap. */
const GOOGLE_KEY = process.env.NEXT_PUBLIC_GOOGLE_MAPS_KEY?.trim() ?? "";
/** Laptop tanpa GPS sering meleset jauh; di atas ini pengguna diberi tahu. */
const POOR_ACCURACY_M = 1000;

const MOVE_HINT = "Klik posisimu di peta untuk mencari dari sana.";
const GEO_ERRORS: Record<number, string> = {
  1: `Izin lokasi ditolak. Izinkan lokasi di pengaturan browser. ${MOVE_HINT}`,
  2: `Lokasi tidak ditemukan. Nyalakan GPS atau Wi-Fi. ${MOVE_HINT}`,
  3: `Pencarian lokasi terlalu lama. ${MOVE_HINT}`,
};

export function HalalMap() {
  const [origin, setOrigin] = useState<LatLon | null>(null);
  const [accuracy, setAccuracy] = useState<number | null>(null);
  const [radius, setRadius] = useState(DEFAULT_RADIUS);
  const [certifiedOnly, setCertifiedOnly] = useState(false);
  const [source, setSource] = useState<PlacesSource>(GOOGLE_KEY ? "google" : "osm");
  const [notice, setNotice] = useState<string | null>(null);
  const [places, setPlaces] = useState<Place[] | null>(null);
  const [status, setStatus] = useState<"idle" | "locating" | "loading">("locating");
  const [error, setError] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const requestRef = useRef<AbortController | null>(null);
  const locateIdRef = useRef(0);
  const googleFailedRef = useRef(false);
  const mapBoxRef = useRef<HTMLDivElement>(null);

  const load = useCallback(async (nextOrigin: LatLon, nextRadius: number) => {
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    setOrigin(nextOrigin);
    setRadius(nextRadius);
    setPlaces(null);
    setActiveId(null);
    setError(null);
    setStatus("loading");
    try {
      const query = new URLSearchParams({
        lat: String(nextOrigin.lat),
        lon: String(nextOrigin.lon),
        radius: String(nextRadius),
        source: googleFailedRef.current ? "osm" : "auto",
      });
      const res = await fetch(`/api/places?${query}`, { signal: controller.signal });
      if (controller.signal.aborted) return;
      if (!res.ok) {
        const data = (await res.json().catch(() => null)) as { error?: string } | null;
        setError(data?.error ?? "Data restoran gagal dimuat. Coba lagi sebentar.");
      } else {
        const data = (await res.json()) as PlacesResponse;
        if (controller.signal.aborted) return;
        setSource(data.source);
        setNotice(data.notice ?? null);
        setPlaces(data.places);
      }
    } catch {
      if (controller.signal.aborted) return;
      setError("Data restoran gagal dimuat. Periksa koneksi, lalu coba lagi.");
    }
    setStatus("idle");
  }, []);

  const locate = useCallback(
    (searchRadius: number) => {
      const id = ++locateIdRef.current;
      navigator.geolocation.getCurrentPosition(
        ({ coords }) => {
          if (id !== locateIdRef.current) return;
          setAccuracy(coords.accuracy);
          void load({ lat: coords.latitude, lon: coords.longitude }, searchRadius);
        },
        (cause) => {
          if (id !== locateIdRef.current) return;
          setStatus("idle");
          setError(
            window.isSecureContext
              ? (GEO_ERRORS[cause.code] ?? GEO_ERRORS[2])
              : `Browser hanya mengizinkan lokasi di localhost atau alamat HTTPS. ${MOVE_HINT}`,
          );
        },
        { enableHighAccuracy: true, timeout: 15_000, maximumAge: 60_000 },
      );
    },
    [load],
  );

  // Halaman ini hanya berguna dengan lokasi, jadi langsung diminta saat dibuka.
  useEffect(() => {
    locate(DEFAULT_RADIUS);
    return () => {
      locateIdRef.current += 1;
      requestRef.current?.abort();
    };
  }, [locate]);

  const moveOrigin = useCallback(
    (point: LatLon) => {
      locateIdRef.current += 1; // abaikan jawaban GPS yang datang belakangan
      setAccuracy(null);
      void load(point, radius);
    },
    [load, radius],
  );

  const sorted = useMemo(() => {
    if (!origin || !places) return [];
    return places
      .map((place) => ({ ...place, distance: distanceMeters(origin, place) }))
      .sort((a, b) => a.distance - b.distance);
  }, [origin, places]);
  const certifiedCount = sorted.filter((place) => place.halal.level === "certified").length;
  // Yang bersertifikat di atas, lalu dari yang terdekat di tiap kelompok.
  const visible = useMemo(
    () =>
      (certifiedOnly ? HALAL_ORDER.slice(0, 1) : HALAL_ORDER).flatMap((level) =>
        sorted.filter((place) => place.halal.level === level),
      ),
    [certifiedOnly, sorted],
  );
  const widerRadius = RADII.find((value) => value > radius);

  const handleGoogleFail = useCallback(() => {
    if (googleFailedRef.current) return;
    googleFailedRef.current = true;
    setSource("osm");
    if (origin) void load(origin, radius);
  }, [load, origin, radius]);

  const selectFromMap = useCallback((id: string) => {
    setActiveId(id);
    document.getElementById(`tempat-${id}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, []);

  function selectFromList(id: string) {
    setActiveId(id);
    mapBoxRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  const busy = status !== "idle";
  const mapProps = {
    center: origin,
    radius,
    places: visible,
    activeId,
    onSelect: selectFromMap,
    onMoveOrigin: moveOrigin,
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col lg:flex-row-reverse">
      <div ref={mapBoxRef} className="relative h-[50dvh] shrink-0 lg:h-auto lg:min-w-0 lg:flex-1">
        {source === "google" ? (
          <GooglePlacesMap apiKey={GOOGLE_KEY} onFail={handleGoogleFail} {...mapProps} />
        ) : (
          <PlacesMap {...mapProps} />
        )}
        <button
          type="button"
          disabled={status === "locating"}
          onClick={() => {
            requestRef.current?.abort();
            setError(null);
            setStatus("locating");
            locate(radius);
          }}
          className="absolute right-3 top-3 rounded-xl bg-white px-4 py-3 text-sm font-bold text-ai-900 shadow-md hover:bg-ai-100 disabled:opacity-70"
        >
          {status === "locating" ? "Mencari lokasi…" : "Lokasi saya"}
        </button>
      </div>

      <section
        aria-label="Daftar restoran"
        aria-busy={busy}
        className="p-4 pb-10 lg:w-[26rem] lg:shrink-0 lg:overflow-y-auto lg:p-5"
      >
        <h1 className="text-2xl font-extrabold leading-tight tracking-tight">
          Restoran Jepang di sekitarmu
        </h1>

        <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-sm font-semibold">
          <label className="flex items-center gap-2">
            Jarak
            <select
              value={radius}
              onChange={(event) => {
                const next = Number(event.target.value);
                if (origin) void load(origin, next);
                else setRadius(next);
              }}
              className="rounded-lg bg-kami-raised px-3 py-2.5"
            >
              {RADII.map((value) => (
                <option key={value} value={value}>
                  {value / 1000} km
                </option>
              ))}
            </select>
          </label>
          <label className="flex cursor-pointer items-center gap-2 py-2.5">
            <input
              type="checkbox"
              checked={certifiedOnly}
              onChange={(event) => {
                setCertifiedOnly(event.target.checked);
                setActiveId(null);
              }}
              className="h-5 w-5 accent-ai-900"
            />
            Hanya yang bersertifikat
          </label>
        </div>

        <div aria-live="polite" className="mt-3">
          {busy && (
            <p className="rounded-2xl bg-kami-raised p-4 font-semibold">
              {status === "locating" ? "Mencari posisimu… Izinkan akses lokasi jika diminta." : "Mencari restoran Jepang…"}
            </p>
          )}
          {error && (
            <div role="alert" className="rounded-2xl bg-merah-soft p-4 text-sm font-medium text-merah-ink">
              <p>{error}</p>
              {origin && (
                <button
                  type="button"
                  onClick={() => void load(origin, radius)}
                  className="mt-3 rounded-lg bg-merah-ink px-4 py-2.5 font-bold text-white"
                >
                  Coba lagi
                </button>
              )}
            </div>
          )}
          {places && accuracy !== null && accuracy > POOR_ACCURACY_M && (
            <p className="mb-3 rounded-2xl bg-kuning-soft p-4 text-sm text-kuning-ink">
              Posisimu bisa meleset sekitar {formatDistance(accuracy)}. {MOVE_HINT}
            </p>
          )}
          {places && notice && (
            <p className="mb-3 rounded-2xl bg-kuning-soft p-4 text-sm text-kuning-ink">{notice}</p>
          )}
          {places && (
            <p className="text-sm font-bold text-ai-700">
              {sorted.length > 0
                ? `${sorted.length} restoran dalam ${radius / 1000} km, ${certifiedCount} bersertifikat halal`
                : `Tidak ada restoran Jepang dalam ${radius / 1000} km.`}
            </p>
          )}
          {places && visible.length === 0 && origin && widerRadius && (
            <button
              type="button"
              onClick={() => void load(origin, widerRadius)}
              className="mt-3 rounded-xl bg-ai-900 px-4 py-3 text-sm font-bold text-white hover:bg-ai-700"
            >
              Perluas ke {widerRadius / 1000} km
            </button>
          )}
        </div>

        <ol className="mt-3 grid grid-cols-1 gap-2">
          {visible.map((place, idx) => (
            <li
              key={place.id}
              id={`tempat-${place.id}`}
            >
              {place.halal.level !== visible[idx - 1]?.halal.level && (
                <h2 className="mb-2 mt-3 text-base font-extrabold">{HALAL_META[place.halal.level].heading}</h2>
              )}
              <div
                className={`rounded-2xl bg-kami-raised ${
                  place.id === activeId ? "shadow-[inset_0_0_0_2px_var(--color-ai-700)]" : ""
                }`}
              >
              <button
                type="button"
                aria-expanded={place.id === activeId}
                onClick={() => selectFromList(place.id)}
                className="flex w-full items-start gap-3 rounded-2xl p-4 text-left hover:bg-ai-100/60"
              >
                <span
                  className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-sm font-bold ${HALAL_META[place.halal.level].chip}`}
                >
                  {idx + 1}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block break-words font-bold">{place.name}</span>
                  <span className="block truncate text-sm text-ai-700">{place.address ?? "Alamat belum tersedia"}</span>
                </span>
                <span className="shrink-0 text-sm font-bold">{formatDistance(place.distance)}</span>
              </button>
              {place.id === activeId && (() => {
                const checkLink = halalCheckLink(place.name, place);
                return (
                  <div className="px-4 pb-4 pl-15 text-sm leading-relaxed text-ai-700">
                    <p className="mb-2">
                      {place.halal.note}
                      {place.halal.sourceUrl && (
                        <>
                          {" "}
                          Sumber:{" "}
                          <a href={place.halal.sourceUrl} target="_blank" rel="noopener noreferrer" className="font-bold underline">
                            {place.halal.sourceName}
                          </a>
                        </>
                      )}
                    </p>
                    {place.address && <p>{place.address}</p>}
                    {place.openingHours && <p className="break-words">Jam buka: {place.openingHours}</p>}
                    <div className="mt-3 flex flex-wrap gap-2 font-bold">
                      <a
                        href={directionsUrl(place)}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="rounded-lg bg-ai-900 px-4 py-2.5 text-white hover:bg-ai-700"
                      >
                        Buka rute
                      </a>
                      {place.googleMapsUrl && (
                        <a
                          href={place.googleMapsUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="rounded-lg bg-ai-100 px-4 py-2.5 text-ai-900 hover:bg-ai-300"
                        >
                          Lihat di Google Maps
                        </a>
                      )}
                      <a
                        href={checkLink.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="rounded-lg bg-ai-100 px-4 py-2.5 text-ai-900 hover:bg-ai-300"
                      >
                        {checkLink.label}
                      </a>
                    </div>
                  </div>
                );
              })()}
              </div>
            </li>
          ))}
        </ol>

        <p className="mt-5 text-sm leading-relaxed text-ai-700">
          Data restoran: {source === "google" ? "Google Maps" : "OpenStreetMap"}. Status sertifikat berlaku untuk
          mereknya, bukan hasil pemeriksaan tiap cabang. Jarak dihitung garis lurus.
        </p>
      </section>
    </div>
  );
}
