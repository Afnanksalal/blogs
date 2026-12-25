import rss from "@astrojs/rss";
import { SITE } from "./site";
import { getPosts, describe } from "./posts";

export async function feed() {
  const posts = await getPosts();
  return rss({
    title: SITE.name,
    description: SITE.description,
    site: SITE.url,
    trailingSlash: true,
    items: posts.map((post) => ({
      title: post.data.title,
      link: `/${post.id}/`,
      pubDate: post.data.date,
      description: describe(post),
      categories: post.data.tags,
      author: `${SITE.email} (${SITE.author})`,
      content: post.rendered?.html,
    })),
    customData: "<language>en</language>",
  });
}
