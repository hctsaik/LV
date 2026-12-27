import { request } from "./api";

// A read-only response is scoped to the active grant, analysis and effect lifetime.
// The parent resolves both app grants before passing selections on to Workflow.
export async function readWorkflowProgress(
  event: MessageEvent, host: Window, runId: string | null,
  grant: string | null | undefined, controller: AbortController,
) {
  if (!event.isTrusted || event.source !== host || !["file://", "null"].includes(event.origin)) return;
  const data = event.data;
  if (data?.type !== "WF_LV_READ" || typeof data.request !== "string") return;
  const answer = (value: object) => {
    if (!controller.signal.aborted) host.postMessage({type:"WF_LV_DATA", request:data.request,...value},"file://")
  }
  if (!runId || !grant) return answer({error:true})
  try {
    const base = "/api/v1/runs/" + encodeURIComponent(runId) + "/cleanlab/versions"
    const timeline = async () => (await request<{versions: {id:number}[]}>(base,
      {signal:controller.signal})).versions
    const versions = await timeline()
    const number = versions.length
    if (number<1 || number>3) return answer({error:true})
    const get = (n:number) => request<{revision:string}>(base+"/"+n+"/selection",{signal:controller.signal})
    const last = await get(number)
    const head = last.revision
    if (number === 1 || head === data.known) return answer({grant,runId,number,head})
    const selections = [await get(1), ...(number===3?[await get(2)]:[]), last]
    if ((await timeline()).length!==number) return answer({grant,runId,retry:true})
    answer({grant,runId,number,head,selections})
  } catch (err) {
    const status = (err as {status?:number})?.status
    // The data owner can reject a temporarily inconsistent source or be
    // changing the version. No contents are included on failed reads.
    answer(status===401 || status===403 ? {error:true} : {grant,runId,retry:true})
  }
}
