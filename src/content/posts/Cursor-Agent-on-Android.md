---
title: "I Put the Official Cursor Agent CLI on an Android Tablet"
date: 2026-07-24
description: "Running the official linux/arm64 cursor-agent natively in Termux: swapping bundled binaries for Bionic builds, patching bundled JS, faking glibc detection, and stubbing native modules through a process.dlopen hook."
tags:
  - Reverse Engineering
  - Android
  - Termux
  - Node.js
  - CLI
  - Open Source
---

![cursor-agent running natively in Termux on an Android tablet.](/posts/cursor-agent-on-android/1.jpg)

Not SSH into my PC.

Not a web UI.

Not a VM.

Termux. On-device. Using my actual Cursor subscription.

Because apparently "not supported" is a challenge.

The goal was simple:

Run the same cursor-agent people use on Linux, on Android.

The reality?

linux/arm64 is not Android/arm64.

First, the bundled Node binary died.

Then ripgrep died.

Then native addons started throwing existential crises because Bionic isn't glibc.

So naturally I spent way too many hours doing things that should probably stay inside a fever dream.

- Replaced bundled binaries with Termux's Node and rg.
- Rebuilt what I could for Bionic.
- Patched Cursor's bundled JS where native bindings hard-failed.
- Faked enough glibc detection to stop it gaslighting itself into thinking it was running musl.
- Hooked `process.dlopen` and injected JS stubs for native modules.
- Re-patched workers because they decided they wanted to forget everything.

Accidentally tried overwriting the running Node binary and got hit with the classic `Text file busy`.

Peak software engineering.

Eventually this happened:

```sh
cursor-agent -p --trust --mode ask "Reply with exactly: OK"
```

Output:

```
OK
```

I just stared at the tablet for a minute.

So I cleaned everything up and released it.

**cursor-termux**

It downloads the official Cursor Agent, swaps the runtime for Termux, applies the patches, installs a preload, creates a proper launcher, and lets you log in with your normal Cursor account.

- Repo: [github.com/Afnanksalal/cursor-termux](https://github.com/Afnanksalal/cursor-termux)
- npm: [npmjs.com/package/cursor-termux](https://www.npmjs.com/package/cursor-termux)

A small disclaimer before someone yells at me:

This is not a native Android port. Some native file indexing and Merkle functionality are stubbed.

Chat and authentication work, but Cursor updates can absolutely break patches because they're applied against bundled code.

That's part of the fun.

Cursor I promise I pay for my subscription. I just... relocated your Linux agent into places it clearly never expected to exist.

If you ever want someone to help make an actual Android/Termux story happen, my DMs are open.

Built with spite, adb, Termux, and an unhealthy inability to accept "unsupported" as an answer.

---

*Originally published on [LinkedIn](https://www.linkedin.com/posts/afnanksalal_cursor-termux-android-activity-7486512754598498305-6vDJ) on 24 July 2026.*
