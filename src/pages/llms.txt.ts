import { SITE } from "../lib/site";
import { getPosts, describe, isoDate } from "../lib/posts";

export async function GET() {
  const posts = await getPosts();
  const lines = [
    `# ${SITE.name}`,
    "",
    `> ${SITE.description}`,
    "",
    `Written by ${SITE.author}. Portfolio: ${SITE.portfolio} · Links: ${SITE.links} · Email: ${SITE.email}`,
    "",
    `The full text of every note is in ${SITE.url}/llms-full.txt.`,
    "",
    "## Notes",
    "",
    ...posts.map(
      (post) => `- [${post.data.title}](${SITE.url}/${post.id}/) (${isoDate(post.data.date)}): ${describe(post)}`,
    ),
    "",
    "## Elsewhere",
    "",
    `- [Portfolio](${SITE.portfolio}): what Afnan is making right now`,
    `- [Links](${SITE.links}): every other place to find him`,
    `- [GitHub](${SITE.github})`,
    `- [RSS](${SITE.url}/index.xml)`,
    "",
  ];
  return new Response(lines.join("\n"), {
    headers: { "Content-Type": "text/plain; charset=utf-8" },
  });
}
