import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  publicDir: "Images",
  server: { port: 5173 },
  build: { outDir: "dist", emptyOutDir: true }
});