import type { HalalStatus } from "@/lib/halal/types";
import { STATUS_META } from "./statusMeta";

interface StatusBadgeProps {
  status: HalalStatus;
  uncertain?: boolean;
}

export function StatusBadge({ status, uncertain = false }: StatusBadgeProps) {
  return (
    <span className="inline-flex flex-wrap items-center gap-1.5">
      <span
        className={`inline-flex items-center rounded-full px-2.5 py-1 text-xs font-bold ${STATUS_META[status].chip}`}
      >
        {STATUS_META[status].short}
      </span>
      {uncertain && (
        <span className="inline-flex items-center rounded-full border border-dashed border-ai-500 px-2.5 py-0.5 text-xs font-semibold text-ai-700">
          Model kurang yakin
        </span>
      )}
    </span>
  );
}
