import path from "node:path";

import { loadEnvConfig } from "@next/env";
import type { NextConfig } from "next";

// Read the repository's root .env (shared with the server) as well as this folder's own .env files.
// Absent in the Docker build, whose context is this folder: there NEXT_PUBLIC_API_URL comes as a build argument.
loadEnvConfig(path.resolve(__dirname, ".."));

const nextConfig: NextConfig = {
  // Self-contained server in .next/standalone, for the Docker image.
  output: "standalone",
};

export default nextConfig;
