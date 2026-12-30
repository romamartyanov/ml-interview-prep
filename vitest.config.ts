import { defineConfig } from "vitest/config";
export default defineConfig({ test: { testTimeout: 30000, include: ["src/**/*.test.ts", "scripts/**/*.test.ts"], exclude: [".worktrees/**", "node_modules/**"] } });
