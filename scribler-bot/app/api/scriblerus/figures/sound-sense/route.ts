import http from "node:http";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 600;

const UPSTREAM = "http://127.0.0.1:8000/scriblerus/figures/sound-sense";

function postUpstream(body: string): Promise<{ status: number; stream: http.IncomingMessage }> {
    return new Promise((resolve, reject) => {
        const req = http.request(
            UPSTREAM,
            {
                method: "POST",
                headers: {
                    Accept: "text/event-stream",
                    "Content-Type": "application/json",
                    "Content-Length": Buffer.byteLength(body),
                },
            },
            (res) => {
                resolve({ status: res.statusCode || 502, stream: res });
            }
        );
        req.setTimeout(0);
        req.on("error", reject);
        req.end(body);
    });
}

/** Same-origin SSE proxy. The rhyme-map run can outlast the rewrite timeout. */
export async function POST(req: Request) {
    const body = await req.text();
    let upstream: { status: number; stream: http.IncomingMessage };
    try {
        upstream = await postUpstream(body || "{\"test\":\"rhyme\"}");
    } catch {
        return Response.json({ error: "API unreachable" }, { status: 502 });
    }
    if (upstream.status >= 400) {
        const raw = await new Promise<string>((resolve) => {
            const chunks: Buffer[] = [];
            upstream.stream.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
            upstream.stream.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
            upstream.stream.on("error", () => resolve(""));
        });
        return new Response(raw || "Sound–sense run failed", { status: upstream.status });
    }
    const nodeStream = upstream.stream;
    const stream = new ReadableStream<Uint8Array>({
        start(controller) {
            let closed = false;
            const finish = () => {
                if (closed) return;
                closed = true;
                try {
                    controller.close();
                } catch {
                    /* already closed */
                }
            };
            nodeStream.on("data", (chunk: Buffer) => {
                try {
                    controller.enqueue(new Uint8Array(chunk));
                } catch {
                    nodeStream.destroy();
                }
            });
            nodeStream.on("end", finish);
            nodeStream.on("error", finish);
            nodeStream.on("aborted", finish);
        },
        cancel() {
            nodeStream.destroy();
        },
    });
    return new Response(stream, {
        status: 200,
        headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            Connection: "keep-alive",
            "X-Accel-Buffering": "no",
        },
    });
}
