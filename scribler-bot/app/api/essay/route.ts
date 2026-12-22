import { readFile } from "fs/promises";
import path from "path";

/** Serve the repo-root working paper. No second Markdown copy in the app. */
export async function GET() {
    const file = path.join(process.cwd(), "..", "ECHO_SENSE_WRITEUP.md");
    try {
        const markdown = await readFile(file, "utf8");
        return new Response(markdown, {
            headers: {
                "Content-Type": "text/markdown; charset=utf-8",
                "Cache-Control": "no-store",
            },
        });
    } catch {
        return new Response("The working paper is not available.", { status: 404 });
    }
}
