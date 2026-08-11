import { API_BASE_URL } from "../constants"

export const fetchData = async(endpoint: string, method: string, args?: any) => {
    const url = new URL(API_BASE_URL + endpoint);
    
    // 1. Prepare options object
    const options: RequestInit = {
        method: method,
    };

    // 2. Separate logic based on HTTP method
    if (method.toUpperCase() === "GET") {
        // GET: Append parameters strictly to the URL
        if (args) {
            for (const arg in args) {
                if (args[arg] !== undefined && args[arg] !== null) {
                    url.searchParams.append(arg, String(args[arg]));
                }
            }
        }
    } else {
        // POST/PUT/PATCH: Send data inside the body as a JSON string
        if (args) {
            options.body = JSON.stringify(args);
            options.headers = {
                "Content-Type": "application/json",
            };
        }
    }

    console.log("OPTIONS here are... ", options);

    try {
        const response = await fetch(url.toString(), options);
        
        if (!response.ok) {
            // throw new Error(`Response status: ${response.status}`);
            const errorBody = await response.json().catch(() => null);
            console.error("Validation error detail:", errorBody);
            throw new Error(`Response status: ${response.status}`);
        }
        
        return await response.json();
    } catch (e: any) {
        console.error(`[ERROR:] ${e.message}`);
        throw e; // Re-throw so the calling component knows it failed
    }
}