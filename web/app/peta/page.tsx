import type { Metadata } from "next";
import { HalalMap } from "@/components/HalalMap";
import { SiteHeader } from "@/components/SiteHeader";

export const metadata: Metadata = {
  title: "Peta halal: restoran Jepang di sekitarmu | HalalLens-JP",
  description: "Cari restoran Jepang terdekat dan lihat status halalnya.",
};

export default function PetaPage() {
  return (
    <div className="flex min-h-dvh flex-col lg:h-dvh">
      <SiteHeader current="peta" />
      <main className="flex min-h-0 flex-1 flex-col">
        <HalalMap />
      </main>
    </div>
  );
}
