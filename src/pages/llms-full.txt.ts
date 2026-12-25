import { SITE } from "../lib/site";
import { getPosts, isoDate } from "../lib/posts";

export async function GET() {
  const posts = await getPosts();
  const header = `# ${SITE.name}: full text\n\n> ${SITE.description}\n\nWritten by ${SITE.author} (${SITE.portfolio}).`;
  const sections = posts.map((post) => {
    const meta = [
      `URL: ${SITE.url}/${post.id}/`,
      `Published: ${isoDate(post.data.date)}`,
      `Author: ${SITE.author}`,
      ...(post.data.tags.length ? [`Tags: ${post.data.tags.join(", ")}`] : []),
    ];
    return `# ${post.data.title}\n\n${meta.join("\n")}\n\n${(post.body ?? "").trim()}`;
  });
  return new Response([header, ...sections].join("\n\n---\n\n") + "\n", {
    headers: { "Content-Type": "text/plain; charset=utf-8" },
  });
}
