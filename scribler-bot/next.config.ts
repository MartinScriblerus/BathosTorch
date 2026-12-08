import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  images: {
    remotePatterns: [
      {
        protocol: "https",
        hostname: "www.researchgate.net",
        pathname: "/**",
      },
    ],
  },
  experimental: {
    // Default rewrite proxy timeout is 30s; sound/sense can exceed that
    // while Ollama invents or the corpus scores candidates.
    proxyTimeout: 300_000,
  },
  async rewrites() {
    return [
      {
        source: "/api-backend/:path*",
        destination: "http://127.0.0.1:8000/:path*",
      },
    ];
  },
};

export default nextConfig;
