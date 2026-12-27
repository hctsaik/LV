import { useEffect } from "react";
import { readWorkflowProgress } from "./workflowProgress";
import { request } from "./api";

// Only the installed shell can address the active, granted detector analysis.
// The website never receives a grant, backend URL, file path or raw worker response.
export function useViewerSync(runId: string | null, grant: string | null | undefined) {
  useEffect(() => {
    if (window.parent === window || window.location.ancestorOrigins?.[0] !== "file://") return;
    const host = window.parent;
    const controller = new AbortController();
    async function receive(event: MessageEvent) {
      if (event.source !== host || !["file://", "null"].includes(event.origin)) return;
      const data = event.data;
      if (data?.type === "WF_LV_READ")
        return readWorkflowProgress(event, host, runId, grant, controller);
      if (data?.type !== "NATIVEAPP_VIEWER_SYNC_V1" || typeof data.requestId !== "string") return;
      const reply = (result: unknown) => host.postMessage({
        type: "NATIVEAPP_VIEWER_RESULT_V1", requestId: data.requestId, result,
      }, "*");
      if (!runId || !grant || (data.runId && data.runId !== runId) || (data.grant && data.grant !== grant)) {
        reply({error: "請在 LV 載入同一份已授權的偵測資料集並建立基準版本。"});
        return;
      }
      try {
        const result = await request<{status: string; number: number; revision: string}>(
          "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/versions/viewer-sync",
          {method: "POST", signal: controller.signal, body: JSON.stringify({
            evidence: data.evidence, commit: data.commit === true, expected_revision: data.expected_revision,
          })},
        );
        if (controller.signal.aborted) return;
        reply({runId, grant, result});
        if (data.commit) window.dispatchEvent(new CustomEvent("lv-viewer-reviewed", {
          detail: {runId, number: result.number, applied: result.status === "applied"},
        }));
      } catch (err) {
        const status = (err as {status?: number})?.status;
        reply({error: status === 409 || status === 422
          ? "LV 來源、交辦或版本不符。請核對資料集與基準版本。"
          : "LV 無法回讀，請確認已建立偵測資料基準並稍後重試。"});
      }
    }
    window.addEventListener("message", receive);
    return () => { controller.abort(); window.removeEventListener("message", receive); };
  }, [runId, grant]);
}
