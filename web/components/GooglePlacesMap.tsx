"use client";

import { useEffect, useRef, useState } from "react";
import { HALAL_META } from "./halalMeta";
import type { PlacesMapProps } from "./PlacesMap";

const INDONESIA = { lat: -2.5, lng: 118 };

declare global {
  interface Window {
    /** Dipanggil Google saat kunci API ditolak. */
    gm_authFailure?: () => void;
    __halalLensMapsReady?: () => void;
  }
}

let loading: Promise<void> | null = null;

function loadGoogleMaps(key: string): Promise<void> {
  loading ??= new Promise<void>((resolve, reject) => {
    window.__halalLensMapsReady = () => resolve();
    const script = document.createElement("script");
    const query = new URLSearchParams({
      key,
      v: "weekly",
      loading: "async",
      libraries: "marker",
      language: "id",
      callback: "__halalLensMapsReady",
    });
    script.src = `https://maps.googleapis.com/maps/api/js?${query}`;
    script.async = true;
    script.onerror = () => {
      loading = null;
      script.remove();
      reject(new Error("Google Maps gagal dimuat."));
    };
    document.head.append(script);
  });
  return loading;
}

interface GooglePlacesMapProps extends PlacesMapProps {
  apiKey: string;
  onFail: () => void;
}

/** Ketentuan Google: hasil Places API hanya boleh ditampilkan di atas peta Google. */
export function GooglePlacesMap({
  apiKey,
  onFail,
  center,
  radius,
  places,
  activeId,
  onSelect,
  onMoveOrigin,
}: GooglePlacesMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [map, setMap] = useState<google.maps.Map | null>(null);

  useEffect(() => {
    let cancelled = false;
    window.gm_authFailure = () => {
      if (!cancelled) onFail();
    };
    loadGoogleMaps(apiKey)
      .then(() => {
        if (cancelled || !containerRef.current) return;
        setMap(
          new google.maps.Map(containerRef.current, {
            center: INDONESIA,
            zoom: 5,
            mapId: "DEMO_MAP_ID",
            clickableIcons: false,
            mapTypeControl: false,
            streetViewControl: false,
            fullscreenControl: false,
            gestureHandling: "greedy",
          }),
        );
      })
      .catch(() => {
        if (!cancelled) onFail();
      });
    return () => {
      cancelled = true;
    };
  }, [apiKey, onFail]);

  useEffect(() => {
    if (!map || !center) return;
    const point = { lat: center.lat, lng: center.lon };
    const circle = new google.maps.Circle({
      map,
      center: point,
      radius,
      strokeColor: "#2c4275",
      strokeWeight: 1.5,
      fillColor: "#2c4275",
      fillOpacity: 0.05,
      clickable: false,
    });
    const dot = document.createElement("span");
    dot.className = "map-origin";
    const marker = new google.maps.marker.AdvancedMarkerElement({ map, position: point, content: dot, title: "Posisimu" });
    const bounds = circle.getBounds();
    if (bounds) map.fitBounds(bounds, 0);
    return () => {
      circle.setMap(null);
      marker.map = null;
    };
  }, [map, center, radius]);

  useEffect(() => {
    if (!map) return;
    const listener = map.addListener("click", (event: google.maps.MapMouseEvent) => {
      if (event.latLng) onMoveOrigin({ lat: event.latLng.lat(), lon: event.latLng.lng() });
    });
    return () => listener.remove();
  }, [map, onMoveOrigin]);

  useEffect(() => {
    if (!map) return;
    const markers = places.map((place, idx) => {
      const active = place.id === activeId;
      const pin = document.createElement("span");
      pin.className = `map-pin ${HALAL_META[place.halal.level].chip}${active ? " map-pin-active" : ""}`;
      pin.textContent = String(idx + 1);
      const marker = new google.maps.marker.AdvancedMarkerElement({
        map,
        position: { lat: place.lat, lng: place.lon },
        content: pin,
        title: `${idx + 1}. ${place.name}`,
        zIndex: active ? 1000 : places.length - idx,
        gmpClickable: true,
      });
      marker.addListener("click", () => onSelect(place.id));
      return marker;
    });
    return () => {
      for (const marker of markers) marker.map = null;
    };
  }, [map, places, activeId, onSelect]);

  useEffect(() => {
    const place = places.find((item) => item.id === activeId);
    if (map && place) map.panTo({ lat: place.lat, lng: place.lon });
  }, [map, places, activeId]);

  return <div ref={containerRef} role="region" aria-label="Peta restoran Jepang" className="h-full w-full bg-ai-100" />;
}
