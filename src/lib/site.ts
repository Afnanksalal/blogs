export const SITE = {
  url: "https://blogs.afnanksalal.com",
  name: "Afnan’s blogs",
  title: "Afnan K Salal · blogs",
  description:
    "Longer write-ups from Afnan K Salal on whatever he was building or learning at the time: AI, embedded systems, robotics, OS dev, and the odd detour.",
  author: "Afnan K Salal",
  email: "hello@afnanksalal.com",
  portfolio: "https://www.afnanksalal.com/",
  links: "https://links.afnanksalal.com/",
  github: "https://github.com/Afnanksalal",
  x: "https://x.com/afnanksalal",
  xHandle: "@afnanksalal",
  linkedin: "https://www.linkedin.com/in/afnanksalal/",
};

export const PERSON_ID = "https://www.afnanksalal.com/#person";

export const person = {
  "@type": "Person",
  "@id": PERSON_ID,
  name: SITE.author,
  url: SITE.portfolio,
  email: `mailto:${SITE.email}`,
  sameAs: [SITE.github, SITE.x, SITE.linkedin, SITE.links, SITE.url + "/"],
};
