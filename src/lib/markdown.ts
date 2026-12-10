// Renders markdown strings stored in YAML (answers, key points) with the same math setup as MDX pages.
import { createMarkdownProcessor } from "@astrojs/markdown-remark";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

let proc: Awaited<ReturnType<typeof createMarkdownProcessor>> | null = null;
export async function md(src: string): Promise<string> {
  proc ??= await createMarkdownProcessor({
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: { themes: { light: "github-light", dark: "github-dark" } },
  });
  return (await proc.render(src)).code;
}
/** Inline variant: strips the wrapping <p> for one-line items. */
export async function mdInline(src: string): Promise<string> {
  return (await md(src)).trim().replace(/^<p>([\s\S]*)<\/p>$/, "$1");
}
