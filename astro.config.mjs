import { defineConfig } from "astro/config";
import react from "@astrojs/react";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

export default defineConfig({
  // Per-checkout cache: worktrees share node_modules via a symlink, so the default
  // node_modules/.astro cache would leak content between branches.
  cacheDir: "./.astro/cache",
  integrations: [react()],
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: { themes: { light: "github-light", dark: "github-dark" } },
  },
});
