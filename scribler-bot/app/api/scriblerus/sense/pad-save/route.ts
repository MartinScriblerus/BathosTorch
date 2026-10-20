import { promises as fs } from "fs";
import path from "path";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const FILENAME = "sense_pad.jsonl";

/** The two project copies the pad, Check Sense and the CLI eval read. */
function targets(): { repo: string; files: string[] } {
    // next runs from scribler-bot/, the repo root is one level up.
    const appRoot = process.cwd();
    const repo = path.resolve(appRoot, "..");
    return {
        repo,
        files: [path.join(repo, FILENAME), path.join(appRoot, "public", FILENAME)],
    };
}

function isLocal(req: Request): boolean {
    const host = (req.headers.get("host") || "").split(":")[0];
    return host === "localhost" || host === "127.0.0.1" || host === "[::1]";
}

/**
 * Write the pad to BOTH project copies in one step (local use only).
 * The previous baseline is kept under training/out/pad_backups/.
 */
export async function POST(req: Request) {
    if (!isLocal(req)) {
        return Response.json(
            { ok: false, message: "Saving the baseline only works on localhost." },
            { status: 403 }
        );
    }
    const text = await req.text();
    const lines = text.split("\n").filter((l) => l.trim());
    let rows = 0;
    for (const line of lines) {
        try {
            const obj = JSON.parse(line);
            if (obj && typeof obj === "object" && obj.id) rows += 1;
        } catch {
            return Response.json(
                { ok: false, message: "That is not a JSONL pad file." },
                { status: 400 }
            );
        }
    }
    if (!rows) {
        return Response.json(
            { ok: false, message: "No pad rows to save." },
            { status: 400 }
        );
    }

    const { repo, files } = targets();
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const backups = path.join(repo, "training", "out", "pad_backups");
    let previous = 0;
    try {
        const old = await fs.readFile(files[0], "utf8");
        previous = old.split("\n").filter((l) => l.trim()).length;
        await fs.mkdir(backups, { recursive: true });
        await fs.writeFile(path.join(backups, `sense_pad-${stamp}.jsonl`), old);
    } catch {
        /* no previous baseline */
    }
    const body = lines.join("\n") + "\n";
    for (const file of files) {
        await fs.writeFile(file, body, "utf8");
    }
    return Response.json({
        ok: true,
        rows,
        previous_rows: previous,
        written: files.map((f) => path.relative(repo, f)),
        backup: previous ? `training/out/pad_backups/sense_pad-${stamp}.jsonl` : null,
    });
}
