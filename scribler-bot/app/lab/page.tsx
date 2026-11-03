"use client";

import Link from "next/link";

/** Empty on purpose. The paper goes here when there is one. */
export default function LabPage() {
    return (
        <div className="lab-shell min-h-screen">
            <header className="lab-hero">
                <div className="lab-hero-inner">
                    <p className="lab-kicker">Scriblerus Lab</p>
                    <h1 className="lab-title">Write-up</h1>
                    <p className="lab-lede">Empty. This is where the paper will go.</p>
                    <p className="lab-nav">
                        <Link href="/">← Research</Link>
                    </p>
                </div>
            </header>
        </div>
    );
}
