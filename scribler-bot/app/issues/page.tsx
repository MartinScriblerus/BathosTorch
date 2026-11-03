"use client";

import Link from "next/link";

/** Stub — editorial issues queue. Figures open from Research nav. */
export default function IssuesPage() {
    return (
        <div className="lab-shell min-h-screen flex flex-col items-center justify-center px-6 text-center">
            <p className="lab-kicker">Issues</p>
            <h1 className="lab-title" style={{ fontSize: "1.75rem" }}>
                Forthcoming
            </h1>
            <p className="lab-lede" style={{ marginLeft: "auto", marginRight: "auto" }}>
                Editorial notes will land here.
            </p>
            <p className="lab-nav">
                <Link href="/">← Research</Link>
            </p>
        </div>
    );
}
