export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const UPSTREAM = "http://127.0.0.1:8000/api/prosody-review/submit";

export async function POST(req: Request) {
    try {
        const upstream = await fetch(UPSTREAM, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: await req.text(),
            cache: "no-store",
        });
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
