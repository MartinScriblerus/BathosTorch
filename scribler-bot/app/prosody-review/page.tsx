"use client";

import ProsodyReview from "../components/ProsodyReview";

export default function ProsodyReviewPage() {
    return (
        <div className="desk-workspace min-h-screen" style={{ background: "#0c1220", color: "#e8ecf4" }}>
            <div className="desk-scroll px-3 sm:px-5 pt-4">
                <ProsodyReview />
            </div>
        </div>
    );
}
