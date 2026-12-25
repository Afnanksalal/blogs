import { getCollection, type CollectionEntry } from "astro:content";

export type Post = CollectionEntry<"posts">;

export const LILIES = ["pencil", "blue", "violet", "mint"] as const;

export async function getPosts(): Promise<Post[]> {
  const posts = await getCollection("posts", ({ data }) => !data.draft);
  return posts.sort((a, b) => b.data.date.getTime() - a.data.date.getTime());
}

function plainText(markdown: string): string {
  return markdown
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\$\$[\s\S]*?\$\$/g, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/^\s{0,3}(#{1,6}|>|[-*+]|\d+\.)\s+/gm, "")
    .replace(/[*_`~|]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function describe(post: Post, max = 160): string {
  if (post.data.description) return post.data.description;
  const paragraphs = (post.body ?? "")
    .split(/\n\s*\n/)
    .map((p) => p.replace(/^\s*#{1,6}\s.*$/gm, "").trim())
    .filter((p) => !/^\s*(```|\$\$|<|!\[|---|\|)/.test(p))
    .map(plainText)
    .filter((p) => p.length > 60);
  const text = paragraphs[0] ?? plainText(post.body ?? "");
  if (text.length <= max) return text;
  const cut = text.slice(0, max - 1);
  return cut.slice(0, cut.lastIndexOf(" ")).replace(/[,;:.\s]+$/, "") + "…";
}

export function readingMinutes(post: Post): number {
  const words = plainText(post.body ?? "").split(" ").length;
  return Math.max(1, Math.round(words / 220));
}

export function formatDate(date: Date): string {
  return date.toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}

export function isoDate(date: Date): string {
  return date.toISOString().slice(0, 10);
}
