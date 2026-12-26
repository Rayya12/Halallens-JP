import type { HalalInfo, LatLon } from "./types";

interface CertifiedBrand {
  brand: string;
  pattern: RegExp;
  certificate?: string;
  sourceName: string;
  sourceUrl: string;
}

/**
 * Merek restoran di Indonesia yang sertifikasi halalnya disebut di sumber berikut.
 * Diperiksa 26 Desember 2026. Tambahkan merek hanya jika ada sumbernya.
 */
export const CERTIFIED_BRANDS: CertifiedBrand[] = [
  {
    brand: "HokBen",
    pattern: /\b(hokben|hoka[ -]?hoka bento)\b/i,
    sourceName: "Pernyataan HokBen di Marketing.co.id",
    sourceUrl:
      "https://marketing.co.id/diusianya-yang-ke-40-hokben-tegaskan-sebagai-brand-lokal-dan-pentingnya-sertifikat-halal/",
  },
  {
    brand: "Gokana",
    pattern: /\bgokana\b/i,
    sourceName: "Laporan Tahunan 2025 PT Champ Resto Indonesia",
    sourceUrl:
      "https://www.idx.co.id/StaticData/NewsAndAnnouncement/ANNOUNCEMENTSTOCK/From_EREP/202605/04f6561fde_d800dd309f.pdf",
  },
  {
    brand: "Raa Cha",
    pattern: /\braa ?cha\b/i,
    sourceName: "Laporan Tahunan 2025 PT Champ Resto Indonesia",
    sourceUrl:
      "https://www.idx.co.id/StaticData/NewsAndAnnouncement/ANNOUNCEMENTSTOCK/From_EREP/202605/04f6561fde_d800dd309f.pdf",
  },
  {
    brand: "Ichiban Sushi",
    pattern: /\bichiban sushi\b/i,
    certificate: "ID00410001350280223",
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/yang-ditunggu-tiba-ichiban-sushi-dapatkan-sertifikat-halal/",
  },
  {
    brand: "Yoshinoya",
    pattern: /\byoshinoya\b/i,
    certificate: "ID00410000275000722",
    sourceName: "BPJPH",
    sourceUrl: "https://bpjph.halal.go.id/cari/sertifikat?produsen=Yoshinoya",
  },
  {
    brand: "Marugame Udon",
    pattern: /\bmarugame\b/i,
    sourceName: "HalalTrip",
    sourceUrl:
      "https://www.halaltrip.com/trip-planning/nearby/restaurants/6893d49f-05b2-4059-8583-27fc760f5e3d",
  },
  {
    brand: "Genki Sushi",
    pattern: /\bgenki sushi\b/i,
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/genki-sushi-halal-kini-makan-sushi-kereta-tak-perlu-ragu-lagi/",
  },
  {
    brand: "Sushi Tei",
    pattern: /\bsushi[ -]?tei\b/i,
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/japanese-flavors-in-halal-cuisine-in-indonesia/",
  },
  {
    brand: "Tom Sushi",
    pattern: /\btom sushi\b/i,
    sourceName: "Pernyataan Sushi Tei Group di Industry.co.id",
    sourceUrl:
      "https://www.industry.co.id/read/136188/sushi-tei-komitmen-kehalalan-rangkul-masyarakat-pecinta-kuliner-di-tanah-air",
  },
  {
    brand: "Shaburi & Kintan Buffet",
    pattern: /\b(shaburi|kintan buffet)\b/i,
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/japanese-flavors-in-halal-cuisine-in-indonesia/",
  },
  {
    brand: "CoCo Ichibanya",
    pattern: /\bcoco ?ichi(banya)?\b/i,
    certificate: "ID31410029316660925",
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/curry-house-coco-ichibanya-halal-nikmati-lezatnya-kari-tanpa-ragu/",
  },
  {
    brand: "Tokyo Belly",
    pattern: /\btokyo belly\b/i,
    certificate: "ID00410007937820823",
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/raih-sertifikasi-halal-makan-di-tokyo-belly-jadi-nyaman-di-hati/",
  },
  {
    brand: "Haraku Ramen",
    pattern: /\bharaku ramen\b/i,
    certificate: "ID00410007963730823",
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/kini-haraku-ramen-kantongi-sertifikat-halal/",
  },
  {
    brand: "Ramen Yuk!",
    pattern: /^ramen yuk\b/i,
    certificate: "ID00410017443340324",
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/berikan-cita-rasa-lidah-indonesia-ramen-yuk-juga-kini-bersertifikat-halal/",
  },
  {
    // Tanda seru wajib: "ramen ya" terlalu umum untuk dianggap merek ini.
    brand: "RamenYa!",
    pattern: /^ramen ?ya!/i,
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/kantongi-sertifikat-halal-makan-di-ramenya-tak-ragu-lagi/",
  },
  {
    brand: "Zundo-Ya",
    pattern: /\bzundo-?ya\b/i,
    certificate: "ID31410034533771125",
    sourceName: "LPPOM MUI",
    sourceUrl: "https://halalmui.org/tak-perlu-ragu-lagi-ramen-zundo-ya-sudah-bersertifikat-halal/",
  },
];

/**
 * Sertifikat di atas hanya berlaku untuk gerai Indonesia: Yoshinoya di Tokyo bukan halal.
 * Batasnya sengaja sempit. Wilayah dekat Malaysia dan Singapura dilewati, jadi beberapa
 * gerai Indonesia di sana (misalnya Dumai, Tarakan) tampil "belum ada data".
 */
export function inIndonesia({ lat, lon }: LatLon): boolean {
  if (lat < -11 || lat > 6 || lon < 95 || lon > 141) return false;
  const malayPeninsula = lat > 1.2 && lon > 99.6 && lon < 104.6;
  const northBorneo = lat > 0.85 && lon > 109.5 && lon < 119.3;
  return !malayPeninsula && !northBorneo;
}

const NOT_HALAL = /\bnon[ -]?halal\b|\bpork\b|\bbabi\b|非ハラール|非ハラル/i;
const HALAL_NAME = /\bhalal\b|ハラール|ハラル/i;

export function statesNotHalal(name: string): boolean {
  return NOT_HALAL.test(name);
}

export function halalInfo(name: string, point: LatLon, osmTag?: string): HalalInfo {
  const match = inIndonesia(point) ? CERTIFIED_BRANDS.find(({ pattern }) => pattern.test(name)) : undefined;
  if (match) {
    const number = match.certificate ? ` Nomor sertifikat: ${match.certificate}.` : "";
    return {
      level: "certified",
      note: `Merek ${match.brand} di Indonesia tercatat bersertifikat halal.${number} Pastikan logo halal terpasang di gerai ini.`,
      sourceName: match.sourceName,
      sourceUrl: match.sourceUrl,
    };
  }
  const claim = (note: string): HalalInfo => ({ level: "claimed", note, sourceName: null, sourceUrl: null });
  if (osmTag === "only") return claim("Pengguna OpenStreetMap menandai semua makanan di sini halal. Belum terbukti bersertifikat.");
  if (osmTag === "yes") return claim("Pengguna OpenStreetMap menandai di sini tersedia makanan halal. Belum terbukti bersertifikat.");
  if (!statesNotHalal(name) && HALAL_NAME.test(name)) {
    return claim("Restoran ini memakai kata halal di namanya. Belum terbukti bersertifikat.");
  }
  return {
    level: "unknown",
    note: "Kami belum punya data halal restoran ini. Bukan berarti tidak halal.",
    sourceName: null,
    sourceUrl: null,
  };
}

function basePlaceName(name: string): string {
  return name.split(/\s[-–|]\s|[,(|@]/)[0].trim() || name;
}

/** Pencarian resmi BPJPH, memakai nama tanpa keterangan cabang. */
export function bpjphSearchUrl(name: string): string {
  return `https://bpjph.halal.go.id/cari/sertifikat?${new URLSearchParams({ produsen: basePlaceName(name) })}`;
}

/** Tautan cek sertifikat sesuai wilayah: BPJPH untuk Indonesia, pencarian sertifikasi untuk luar negeri. */
export function halalCheckLink(name: string, point: LatLon): { label: string; url: string } {
  if (inIndonesia(point)) {
    return { label: "Cek di BPJPH", url: bpjphSearchUrl(name) };
  }
  return {
    label: "Cari info halal",
    url: `https://www.google.com/search?${new URLSearchParams({ q: `${basePlaceName(name)} halal certification` })}`,
  };
}
