---
title: "So... I Went Back for Port 8899"
date: 2026-09-12
description: "Reverse engineering a T18060 / V380 WiFi camera past RTSP: port 8899 turned out to be ONVIF, while the ignored port 8800 hid the proprietary protocol, an encrypted device password, and two-way audio."
tags:
  - Reverse Engineering
  - IoT
  - Local First
  - Privacy
  - Cybersecurity
  - C#
---

![Camera Verse, a native Windows app showing the camera's live view with pan controls and two-way audio.](/posts/camera-verse-port-8899/1.jpg)

In my last post, I reverse engineered my T18060 WiFi camera and got the RTSP stream running completely locally.

The problem was simple: recordings either stayed on the SD card inside the camera or went to the vendor cloud.

If someone steals the camera, they take the SD card and the evidence with it. So I built Camera Verse to keep off-camera backups on my own PC.

That worked.

But 8899 was still sitting there.

Also, the Electron + React + Python + Flask stack was annoying me. Four runtimes for a camera app felt stupid, so I rewrote the whole thing in C# / WPF.

One native Windows app, ffmpeg embedded and native Windows audio.

![The Camera Verse C# project: models, services for audio, ONVIF PTZ, recording, scheduling and V380 discovery, and views.](/posts/camera-verse-port-8899/2.jpg)

Then I opened 8899.

I was expecting some ugly proprietary protocol.

It was ONVIF 🤦

The camera identified itself as V380 / Macrovideo hardware. Pan worked. Home worked. A bunch of other controls returned 200 OK and did nothing.

But what I actually wanted was two-way audio.

RTSP had no audio.

ONVIF audio wasn't implemented.

So I scanned again and found a port I had ignored: 8800

That was the real rabbit hole.

8800 was running the proprietary media/control protocol. I pulled apart the native ARM64 library, traced enough to understand authentication and audio, and eventually got valid login packets working.

Then I hit another problem.

I didn't know the device password.

It wasn't my cloud password, and changing the ONVIF password did nothing.

But the official app knew it.

So I put my PC between my phone and camera, intercepted my own traffic and captured the login packet.

The password was encrypted.

Except one key was hardcoded in the software...

and the other key was literally sent inside the same packet 😭

Since I'd already figured out the encryption flow, I could reverse it.

Decrypt once.

Decrypt again.

Remove the padding.

There was my camera password.

Sent it through my implementation.

Authenticated.

Then came encrypted IMA ADPCM audio, static, silence, and one annoying .NET garbage collector bug that kept moving audio structures after I'd handed them to Windows 💀

![The IMA ADPCM step and index tables used to decode the camera's audio.](/posts/camera-verse-port-8899/3.jpg)

Pinned the buffers, fixed the playback pipeline, implemented the mic path...

and two-way audio worked.

Camera Verse now has:

- 1080p local live video
- Hourly off-camera backups
- Snapshots
- Pan controls
- Live camera audio
- Full talk-back through the speaker

All directly over my LAN.

No vendor cloud required for normal operation. No subscription. No vendor app.

The funniest part?

I spent the first post suspicious of 8899.

8899 was basically ONVIF.

8800, the port I ignored, was hiding almost everything I wanted.

8899 answered.

8800 confessed.

Now I actually control the camera I paid for 🔓

I'll write a detailed step-by-step guide in a week or so for people who want to learn more about reverse engineering, especially those who care about where their data is stored and want to understand what their devices are actually doing.

---

*Originally published on [LinkedIn](https://www.linkedin.com/posts/afnanksalal_reverseengineering-iot-localfirst-activity-7504647689205329921-zlcm) on 12 September 2026.*
