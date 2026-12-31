// Renders markdown strings stored in YAML (answers, key points) with the same math setup as MDX pages.
import { createMarkdownProcessor } from "@astrojs/markdown-remark";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

let proc: Awaited<ReturnType<typeof createMarkdownProcessor>> | null = null;

/**
 * remark-math renders `$$…$$` as display math only when the `$$` fences are on their own lines;
 * `$$x$$` written on one line becomes inline math. A formula alone on its line is always meant as
 * display math, so split such lines into the fenced form (keeping the indentation for list items).
 */
export function displayMathOnOwnLine(src: string): string {
  return src.replace(/^([ \t]*)\$\$([^\n$]+)\$\$[ \t]*$/gm, (_m, ind: string, body: string) => `${ind}$$\n${ind}${body.trim()}\n${ind}$$`);
}

export async function md(src: string): Promise<string> {
  proc ??= await createMarkdownProcessor({
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: { themes: { light: "github-light", dark: "github-dark" } },
  });
  return (await proc.render(displayMathOnOwnLine(src))).code;
}
/** Inline variant: strips the wrapping <p> for one-line items. */
export async function mdInline(src: string): Promise<string> {
  return (await md(src)).trim().replace(/^<p>([\s\S]*)<\/p>$/, "$1");
}
