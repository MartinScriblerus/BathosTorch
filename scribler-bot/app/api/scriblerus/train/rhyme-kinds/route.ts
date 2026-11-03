export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 120;

const UPSTREAM = "http://127.0.0.1:8000/scriblerus/train/rhyme-kinds";

/** Propose named rhyme kinds; writes nothing on disk. */
export async function POST(req: Request) {
    const body = await req.arrayBuffer();
    const contentType = req.headers.get("content-type") || "multipart/form-data";
    const url = new URL(req.url);
    const qs = url.search;
    const upstream = await fetch(UPSTREAM + qs, {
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
