"use client";

import { ParentSize } from "@visx/responsive";
import type { ReactNode } from "react";

/** ParentSize often reports width 0 on first paint — skip empty SVGs. */
export default function ChartFrame({
    height,
    className,
    children,
}: {
    height: number;
    className?: string;
    children: (dims: { width: number; height: number }) => ReactNode;
}) {
    return (
        <div className={className ?? "lab-chart"} style={{ height, width: "100%" }}>
            <ParentSize debounceTime={10}>
                {({ width }) =>
                    width > 16 ? children({ width, height }) : <div style={{ height }} aria-hidden />
                }
            </ParentSize>
        </div>
    );
}
