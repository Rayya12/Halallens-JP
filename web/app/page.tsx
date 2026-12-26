import { DetectWorkbench } from "@/components/DetectWorkbench";
import { SiteHeader } from "@/components/SiteHeader";

export default function Home() {
  return (
    <>
      <SiteHeader current="deteksi" />
      <main className="mx-auto w-full max-w-6xl px-4 pb-16 pt-6 sm:px-6 sm:pt-10">
        <DetectWorkbench />
      </main>
    </>
  );
}
