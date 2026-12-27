import { proxyHitl } from "../../../hitlProxy";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(req: Request) {
    return proxyHitl(req, "scriblerus/feedback/contrary");
}
