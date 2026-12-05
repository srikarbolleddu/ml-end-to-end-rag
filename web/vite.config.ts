import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Served from https://srikarbolleddu.github.io/ml-end-to-end-rag/
export default defineConfig({
  base: "./",
  plugins: [react()],
});
