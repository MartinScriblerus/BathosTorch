export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const UPSTREAM = "http://127.0.0.1:8000/api/prosody-review/next";

export async function GET() {
    try {
        const upstream = await fetch(UPSTREAM, { cache: "no-store" });
        return new Response(upstream.body, {
            status: upstream.status,
            headers: {
                "Content-Type":
                    upstream.headers.get("content-type") || "application/json",
            },
        });
    } catch {
        return Response.json(
            { detail: "Prosody review API is not running." },
            { status: 503 }
        );
    }
}
