import http from "node:http";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

const UPSTREAM = "http://127.0.0.1:8000/scriblerus/ask";
const MARK = "scribler:search";

function clip(value: unknown, n = 100): string {
    const text = String(value ?? "").replace(/\s+/g, " ").trim();
    return text.length <= n ? text : `${text.slice(0, n - 1)}…`;
}

function trace(step: string, fields: Record<string, unknown>) {
    const parts = [`${MARK} step=${clip(step, 40)}`];
    for (const [key, value] of Object.entries(fields)) {
        if (value == null || value === "") continue;
        parts.push(`${key}=${clip(value)}`);
    }
    console.log(parts.join(" "));
}

type Upstream = {
    status: number;
    contentType: string;
    stream: http.IncomingMessage;
};

function postUpstream(body: string): Promise<Upstream> {
    return new Promise((resolve, reject) => {
        const req = http.request(
            UPSTREAM,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    Accept: "text/event-stream",
                    "Content-Length": Buffer.byteLength(body),
                },
            },
            (res) => {
                resolve({
                    status: res.statusCode || 502,
                    contentType: String(res.headers["content-type"] || ""),
                    stream: res,
                });
            }
        );
        req.setTimeout(0);
        req.on("error", reject);
        req.write(body);
        req.end();
    });
}

/** Same-origin SSE proxy so the spinner can show graph previews without CORS or rewrite buffering. */
export async function POST(req: Request) {
    const body = await req.text();
    let ask = "";
    let relation = "";
    try {
        const parsed = JSON.parse(body) as { question?: string; relation?: string };
        ask = clip(parsed.question);
        relation = clip(parsed.relation, 40);
    } catch {
        ask = "";
    }
    trace("proxy.ask", { relation, ask });
    let upstream: Upstream;
    try {
        upstream = await postUpstream(body);
    } catch (err) {
        trace("proxy.upstream", { status: "fail", error: err instanceof Error ? err.message : err });
        return Response.json({ error: "API unreachable" }, { status: 502 });
    }
    trace("proxy.upstream", { status: upstream.status, type: upstream.contentType });
    if (upstream.status >= 400) {
        const raw = await new Promise<string>((resolve, reject) => {
            const chunks: Buffer[] = [];
            upstream.stream.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
            upstream.stream.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
            upstream.stream.on("error", reject);
        }).catch(() => "");
        trace("proxy.upstream", { status: upstream.status, body: raw });
        return new Response(raw, { status: upstream.status });
    }
    const encoder = new TextEncoder();
    const nodeStream = upstream.stream;
    // Keep the browser↔proxy pipe alive during long quiet corpus/Ollama stretches.
    // SSE comments are ignored by the client parser; they do not invent a result.
    // Quiet Ollama invent/verify stretches regularly exceed 15s; ping often
    // so browser/proxy idle cuts do not kill the Ask before type=done.
    const HEARTBEAT_MS = 5_000;
    let heartbeat: ReturnType<typeof setInterval> | null = null;
    const stream = new ReadableStream<Uint8Array>({
        start(controller) {
            let closed = false;
            let lastByteAt = Date.now();
            heartbeat = setInterval(() => {
                if (closed) return;
                // Only ping when upstream has been quiet — avoid noise during busy streams.
                if (Date.now() - lastByteAt < HEARTBEAT_MS - 500) return;
                try {
                    controller.enqueue(
                        encoder.encode(`: keepalive ${Date.now()}\n\n`)
                    );
                } catch {
                    if (heartbeat) clearInterval(heartbeat);
                    heartbeat = null;
                }
            }, HEARTBEAT_MS);
            const finish = (step: string, error?: unknown) => {
                if (closed) return;
                closed = true;
                if (heartbeat) {
                    clearInterval(heartbeat);
                    heartbeat = null;
                }
                if (error != null) {
                    trace(step, { ask, error });
                    try {
                        controller.enqueue(
                            encoder.encode(
                                `data: ${JSON.stringify({
                                    type: "done",
                                    phase: "error",
                                    error: clip(error),
                                    preview: "Search stream cut",
                                })}\n\n`
                            )
                        );
                    } catch {
                        /* client already gone */
                    }
                } else {
                    trace(step, { ask });
                }
                try {
                    controller.close();
                } catch {
                    /* already closed */
                }
            };
            nodeStream.on("data", (chunk: Buffer) => {
                lastByteAt = Date.now();
                try {
                    controller.enqueue(new Uint8Array(chunk));
                } catch {
                    nodeStream.destroy();
                }
            });
            nodeStream.on("end", () => finish("proxy.end"));
            nodeStream.on("error", (err) => finish("proxy.cut", err instanceof Error ? err.message : err));
            nodeStream.on("aborted", () => finish("proxy.cut", "upstream aborted"));
        },
        cancel() {
            if (heartbeat) {
                clearInterval(heartbeat);
                heartbeat = null;
            }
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
