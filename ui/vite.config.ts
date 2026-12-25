import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const gateway = "http://127.0.0.1:8000";
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": gateway, "/ws": { target: gateway, ws: true } } },
  build: { chunkSizeWarningLimit: 1500 },
});
