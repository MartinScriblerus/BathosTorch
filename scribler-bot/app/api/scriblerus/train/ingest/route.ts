export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

const UPSTREAM = "http://127.0.0.1:8000/scriblerus/train/ingest";

/** Same-origin SSE proxy for Calibrate Sound progress. */
export async function POST(req: Request) {
    const body = await req.arrayBuffer();
    const contentType = req.headers.get("content-type") || "multipart/form-data";
    const accept = req.headers.get("accept") || "text/event-stream";
    const upstream = await fetch(UPSTREAM, {
        method: "POST",
        headers: {
            "Content-Type": contentType,
            Accept: accept,
        },
        body,
        cache: "no-store",
    });
    return new Response(upstream.body, {
        status: upstream.status,
        headers: {
            "Content-Type":
                upstream.headers.get("content-type") || "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            Connection: "keep-alive",
            "X-Accel-Buffering": "no",
        },
    });
}
