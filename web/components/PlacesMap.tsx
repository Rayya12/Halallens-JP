"use client";

import "leaflet/dist/leaflet.css";
import type { LayerGroup, LeafletMouseEvent, Map as LeafletMap } from "leaflet";
import { useEffect, useRef, useState } from "react";
import type { LatLon, Place } from "@/lib/places/types";
import { HALAL_META } from "./halalMeta";

type Leaflet = typeof import("leaflet");

const TILE_URL =
  process.env.NEXT_PUBLIC_TILE_URL ?? "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const INDONESIA: [number, number] = [-2.5, 118];

export interface PlacesMapProps {
  center: LatLon | null;
  radius: number;
  places: Place[];
  activeId: string | null;
  onSelect: (id: string) => void;
  /** Klik di peta memindahkan titik pencarian. */
  onMoveOrigin: (point: LatLon) => void;
}

/** Nomor penanda sama dengan nomor di daftar restoran. */
export function PlacesMap({ center, radius, places, activeId, onSelect, onMoveOrigin }: PlacesMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [ready, setReady] = useState<{ L: Leaflet; map: LeafletMap; layer: LayerGroup } | null>(null);

  // Leaflet menyentuh `window`, jadi hanya dimuat di browser.
  useEffect(() => {
    let cancelled = false;
    let map: LeafletMap | null = null;
    void import("leaflet").then((module) => {
      if (cancelled || !containerRef.current) return;
      const L = (module.default ?? module) as Leaflet;
      map = L.map(containerRef.current).setView(INDONESIA, 5);
      L.tileLayer(TILE_URL, {
        maxZoom: 19,
        referrerPolicy: "strict-origin-when-cross-origin",
        attribution:
          '&copy; <a href="https://www.openstreetmap.org/copyright">Kontributor OpenStreetMap</a>',
      }).addTo(map);
      setReady({ L, map, layer: L.layerGroup().addTo(map) });
    });
    return () => {
      cancelled = true;
      map?.remove();
      setReady(null);
    };
  }, []);

  useEffect(() => {
    if (!ready || !center) return;
    const { L, map } = ready;
    map.fitBounds(L.latLng(center.lat, center.lon).toBounds(radius * 2), { animate: false });
  }, [ready, center, radius]);

  useEffect(() => {
    if (!ready) return;
    const { map } = ready;
    const handleClick = (event: LeafletMouseEvent) => {
      const { lat, lng } = event.latlng.wrap();
      onMoveOrigin({ lat, lon: lng });
    };
    map.on("click", handleClick);
    return () => {
      map.off("click", handleClick);
    };
  }, [ready, onMoveOrigin]);

  useEffect(() => {
    if (!ready) return;
    const { L, layer } = ready;
    layer.clearLayers();
    if (center) {
      const point: [number, number] = [center.lat, center.lon];
      L.circle(point, { radius, color: "#2c4275", weight: 1.5, fillOpacity: 0.05, interactive: false }).addTo(layer);
      L.circleMarker(point, {
        radius: 8,
        color: "#ffffff",
        weight: 3,
        fillColor: "#2c4275",
        fillOpacity: 1,
        interactive: false,
      }).addTo(layer);
    }
    places.forEach((place, idx) => {
      const active = place.id === activeId;
      L.marker([place.lat, place.lon], {
        icon: L.divIcon({
          className: "",
          iconSize: [32, 32],
          html: `<span class="map-pin ${HALAL_META[place.halal.level].chip}${active ? " map-pin-active" : ""}">${idx + 1}</span>`,
        }),
        alt: `${idx + 1}. ${place.name}`,
        zIndexOffset: active ? 100_000 : (places.length - idx) * 100,
      })
        .on("click", () => onSelect(place.id))
        .addTo(layer);
    });
  }, [ready, center, radius, places, activeId, onSelect]);

  useEffect(() => {
    const place = places.find((item) => item.id === activeId);
    if (ready && place) ready.map.panTo([place.lat, place.lon]);
  }, [ready, places, activeId]);

  return (
    <div
      ref={containerRef}
      role="region"
      aria-label="Peta restoran Jepang"
      className="isolate h-full w-full bg-ai-100"
    />
  );
}
