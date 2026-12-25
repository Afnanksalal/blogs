# Afnan’s notes

Longer notes on whatever I was building or learning at the time. Read them at [blogs.afnanksalal.com](https://blogs.afnanksalal.com/).

The rest of me: [portfolio](https://www.afnanksalal.com/) · [links](https://links.afnanksalal.com/) · [hello@afnanksalal.com](mailto:hello@afnanksalal.com)

## Writing a note

Add a Markdown file to `src/content/posts/`. The filename becomes the URL, so `My-Note.md` is served at `/My-Note/`.

```yaml
---
title: "My note"
date: 2026-12-25
description: "Optional. One or two sentences for search results and link previews."
tags:
  - Something
---
```

Without a `description`, the first real paragraph is used. Math works with `$inline$` and `$$block$$`.

## Running it

```bash
npm install
npm run dev     # http://localhost:4321
npm run build   # static site in dist/
```

Built with [Astro](https://astro.build) and deployed on Vercel. Each build also generates link-preview images (`/og/*.png`), an RSS feed (`/index.xml`), a sitemap, and `llms.txt` / `llms-full.txt` for AI crawlers.

## License

The writing is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The lily illustrations in `public/art/` are by [Lyra](https://lyradossier.vercel.app/) and are not covered by that license.
