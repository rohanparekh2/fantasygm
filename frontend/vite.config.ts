import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the app at :5173 and forwards /api to `fantasygm serve` on :8000.
// `npm run build` writes into the Python package, so `fantasygm serve` serves it directly.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { outDir: "../src/fantasygm/web/static", emptyOutDir: true },
});
