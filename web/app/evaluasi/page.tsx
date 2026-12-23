import { EvaluationDashboard } from "@/components/EvaluationDashboard";
import { SiteHeader } from "@/components/SiteHeader";
import { loadEvaluationReports } from "@/lib/evaluation/loadReports";

export const dynamic = "force-dynamic";

export default function EvaluasiPage() {
  const bundle = loadEvaluationReports();

  return (
    <>
      <SiteHeader />
      <main className="mx-auto w-full max-w-6xl px-4 pb-16 pt-6 sm:px-6 sm:pt-10">
        <EvaluationDashboard bundle={bundle} />
      </main>
    </>
  );
}
