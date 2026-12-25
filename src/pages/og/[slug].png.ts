import type { APIRoute } from "astro";
import { renderCard } from "../../og/card";
import { getPosts, formatDate, readingMinutes, type Post } from "../../lib/posts";

export async function getStaticPaths() {
  const posts = await getPosts();
  return [
    { params: { slug: "index" }, props: { post: undefined } },
    ...posts.map((post) => ({ params: { slug: post.id }, props: { post } })),
  ];
}

export const GET: APIRoute<{ post?: Post }> = async ({ props }) => {
  const { post } = props;
  const png = await renderCard(
    post
      ? {
          kicker: "afnan’s blogs",
          title: post.data.title,
          footer: `${formatDate(post.data.date)} · ${readingMinutes(post)} min read · blogs.afnanksalal.com`,
        }
      : {
          kicker: "blogs from the workbench",
          title: "Things I wrote down.",
          footer: "Afnan K Salal · blogs.afnanksalal.com",
        },
  );
  return new Response(new Uint8Array(png), { headers: { "Content-Type": "image/png" } });
};
