export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

const UPSTREAM = "http://127.0.0.1:8000/scriblerus/ask";

/** Same-origin SSE proxy so the spinner can show graph previews without CORS or rewrite buffering. */
export async function POST(req: Request) {
    const body = await req.text();
    const upstream = await fetch(UPSTREAM, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream",
        },
        body,
        cache: "no-store",
    });
    return new Response(upstream.body, {
        status: upstream.status,
        headers: {
            "Content-Type": upstream.headers.get("content-type") || "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            Connection: "keep-alive",
            "X-Accel-Buffering": "no",
        },
    });
}
