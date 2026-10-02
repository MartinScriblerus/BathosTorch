export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 600;

const UPSTREAM = "http://127.0.0.1:8000/scriblerus/train/dry-run";

/** Same-origin JSON proxy so Try quiz is not killed by the 120s rewrite timeout. */
export async function POST(req: Request) {
    const body = await req.arrayBuffer();
    const contentType = req.headers.get("content-type") || "multipart/form-data";
    const upstream = await fetch(UPSTREAM, {
        method: "POST",
        headers: { "Content-Type": contentType },
        body,
        cache: "no-store",
    });
    return new Response(upstream.body, {
        status: upstream.status,
        headers: {
            "Content-Type":
                upstream.headers.get("content-type") || "application/json",
        },
    });
}
