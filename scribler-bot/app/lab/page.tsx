"use client";

import Link from "next/link";

/**
 * Reserved for a future paper / results write-up.
 * Method charts live on Calibrate Sound; live Ask charts live under Research → Figures.
 */
export default function LabPage() {
    return (
        <div className="lab-shell min-h-screen">
            <header className="lab-hero">
                <div className="lab-hero-inner">
                    <p className="lab-kicker">Scriblerus Lab</p>
                    <h1 className="lab-title">Research write-up</h1>
                    <p className="lab-lede">
                        This route will hold a paper-style results page once the angle is set.
                        Method figures for Sound calibration are on Calibrate Sound; live Ask
                        figures stay under Research → Figures.
                    </p>
                    <p className="lab-nav">
                        <Link href="/">← Research</Link>
                        <span aria-hidden> · </span>
                        <span className="opacity-70">Open Calibrate Sound from Research for method charts</span>
                        <span aria-hidden> · </span>
                        <a
                            href="https://github.com/sravanareddy/rhymedata"
                            target="_blank"
                            rel="noreferrer"
                        >
                            Chicago rhymedata
                        </a>
                    </p>
                </div>
            </header>
        </div>
    );
}
