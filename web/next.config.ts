import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  output: "standalone",
  // Hanya untuk `next dev`: izinkan HP di Wi-Fi yang sama membuka aplikasi lewat IP laptop.
  allowedDevOrigins: ["192.168.*.*", "10.*.*.*", "172.20.10.*"],
  serverExternalPackages: ["onnxruntime-node", "sharp"],
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
