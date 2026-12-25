import { readFileSync } from "node:fs";
import { join } from "node:path";
import satori from "satori";
import { Resvg } from "@resvg/resvg-js";

const root = process.cwd();
const font = (file: string) => readFileSync(join(root, "src/og/fonts", file));
const lily = (name: string) =>
  `data:image/png;base64,${readFileSync(join(root, "public/art", `lily-${name}.png`)).toString("base64")}`;

const fonts = [
  { name: "Lora", data: font("Lora-Regular.ttf"), weight: 400 as const, style: "normal" as const },
  { name: "DM Sans", data: font("DMSans-Medium.ttf"), weight: 500 as const, style: "normal" as const },
  { name: "Kalam", data: font("Kalam-Light.ttf"), weight: 300 as const, style: "normal" as const },
];

type Node = { type: string; props: Record<string, unknown> };
const h = (type: string, style: Record<string, unknown>, children?: unknown, extra = {}): Node => ({
  type,
  props: { style, children, ...extra },
});

function titleSize(title: string) {
  if (title.length > 80) return 46;
  if (title.length > 50) return 56;
  return 68;
}

export async function renderCard({
  kicker,
  title,
  footer,
}: {
  kicker: string;
  title: string;
  footer: string;
}): Promise<Buffer> {
  const tree = h(
    "div",
    {
      width: "100%",
      height: "100%",
      display: "flex",
      position: "relative",
      background: "#d2d1c0",
      color: "#373344",
    },
    [
      h("div", {
        position: "absolute",
        top: 14,
        left: 14,
        right: 14,
        bottom: 14,
        border: "1px solid #605039",
      }),
      h("img", { position: "absolute", top: 36, right: 40, width: 300, transform: "rotate(6deg)" }, undefined, {
        src: lily("blue"),
      }),
      h("img", { position: "absolute", bottom: 30, right: 150, width: 230, transform: "rotate(-8deg)" }, undefined, {
        src: lily("mint"),
      }),
      h("div", { position: "absolute", top: 84, left: 80, width: 760, display: "flex", flexDirection: "column" }, [
        h(
          "div",
          { fontFamily: "Kalam", fontSize: 34, color: "#66536e", transform: "rotate(-3deg)", marginBottom: 22 },
          kicker,
        ),
        h("div", { fontFamily: "Lora", fontSize: titleSize(title), lineHeight: 1.15, letterSpacing: -1.5 }, title),
      ]),
      h(
        "div",
        { position: "absolute", left: 80, bottom: 58, fontFamily: "DM Sans", fontSize: 24, color: "#625d65" },
        footer,
      ),
    ],
  );

  const svg = await satori(tree as never, { width: 1200, height: 630, fonts });
  return new Resvg(svg, { fitTo: { mode: "width", value: 1200 } }).render().asPng();
}
