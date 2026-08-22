import { useState } from "react";

export default function useSoundAndSense() {
    const [sources,setSources] = useState<string[]>([]);
    const [sensesLimit, setSensesLimit] = useState(10);
    const [sourcesLimit, setSourcesLimit] = useState(10);
    const [minMax, setMinMax] = useState<number[]>([8, 12]);

    const sourcesObj = () => {
        return sources;
    }

}