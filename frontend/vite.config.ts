import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Proxy all /api/* requests to the FastAPI backend so the React dev server
    // doesn't need to worry about CORS or hostnames during development.
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    // Production build outputs into webapp/static/dist by default if you copy
    // the build out — see README.md. Keep dist relative so the project is
    // portable without that step.
    outDir: "dist",
    sourcemap: true,
  },
});
