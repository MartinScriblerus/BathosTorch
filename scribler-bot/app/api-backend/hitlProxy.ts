import http from "node:http";

export const runtime = "nodejs";

const RETRYABLE = new Set(["ECONNRESET", "ECONNREFUSED", "EPIPE", "ECONNABORTED", "ETIMEDOUT"]);

type Upstream = {
    status: number;
    contentType: string;
    body: string;
};

function postOnce(path: string, body: string): Promise<Upstream> {
    return new Promise((resolve, reject) => {
        const req = http.request(
            `http://127.0.0.1:8000/${path}`,
            {
                method: "POST",
                // A fresh socket avoids the rewrite proxy's stale keep-alive reset.
                agent: false,
                headers: {
                    "Content-Type": "application/json",
                    "Content-Length": Buffer.byteLength(body),
                    Connection: "close",
                },
            },
            (res) => {
                const chunks: Buffer[] = [];
                res.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
                res.on("end", () =>
                    resolve({
                        status: res.statusCode || 502,
                        contentType: String(res.headers["content-type"] || "application/json"),
                        body: Buffer.concat(chunks).toString("utf8"),
                    })
                );
                res.on("error", reject);
            }
        );
        req.setTimeout(15_000, () => {
            req.destroy(Object.assign(new Error("upstream timeout"), { code: "ETIMEDOUT" }));
        });
        req.on("error", reject);
        req.write(body);
        req.end();
    });
}

function retryable(err: unknown): boolean {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    return Boolean(code && RETRYABLE.has(code));
}

/** Same-origin Contrary HITL proxy that survives a reset upstream socket. */
export async function proxyHitl(req: Request, path: string): Promise<Response> {
    const body = await req.text();
    let lastError: unknown;
    for (let attempt = 0; attempt < 3; attempt++) {
        try {
            const upstream = await postOnce(path, body);
            return new Response(upstream.body, {
                status: upstream.status,
                headers: { "Content-Type": upstream.contentType },
            });
        } catch (err) {
            lastError = err;
            if (!retryable(err) || attempt === 2) break;
            await new Promise((resolve) => setTimeout(resolve, 120 * (attempt + 1)));
        }
    }
    const message = lastError instanceof Error ? lastError.message : "API unreachable";
    return Response.json({ detail: `HITL upstream failed: ${message}` }, { status: 502 });
}
