---
title: "I Reverse Engineered a Drone Ground-Control App Because I Needed to Know Where My Flight Data Goes"
date: 2026-08-02
description: "A controlled security review of Skydroid Fly v3.6.6: recurring cloud telemetry with drone serial and GPS, a cloud-delivered command path, and vendor endpoints on plain HTTP."
tags:
  - Reverse Engineering
  - Drone Security
  - Android Security
  - Privacy
  - IoT Security
  - UAV
---

![I reverse engineered my drone app, because 'trust me' is not a privacy policy.](/posts/drone-ground-control/cover.jpg)

A drone is not just a camera in the air.

It has a location, an altitude, a serial number, a flight path, a controller, and sometimes a live video link. The app on the ground station can become the bridge between all of that information and the internet.

That is why I decided to inspect the Android application I use with my drone: **Skydroid Fly v3.6.6**.

My concern was simple. I wanted to know what the application transmits, when it transmits it, and whether any cloud-delivered action could affect a connected aircraft.

This was a controlled security review. I analysed the APK locally, ran it in an isolated Android emulator, observed its behaviour without connecting a real drone or signing in to an account, and captured memory from a sandbox-only debug build. I did not access anyone else’s account, evade authentication, alter a vendor system, or test live exploitation.

### Scope and limits

Before getting into the findings, an important distinction:

This research does **not** prove that Skydroid is malicious. It does **not** prove that data is sent to China specifically. It does **not** prove that an outside attacker can hijack a drone.

It does show that the Android client contains code to collect and transmit sensitive flight-related data, that it has a cloud-delivered command-processing path, and that some of the identified vendor endpoints use plain HTTP.

Those are real design and privacy questions, even without a public exploit.

### The application examined

The APK I analysed identified itself as:

```
Application: Skydroid Fly
Package: com.skydroid.fly
Version: 3.6.6
```

The signing certificate identified the publisher as:

```
CN=skydroid
OU=skydroid
O=skydroid
L=quanzhou
ST=fujian
C=cn
```

The currently identified operating company is **Skydroid Technology (Fujian) Co., Ltd.**, also known in Chinese as 云卓科技（福建）有限公司. It was formerly known as Quanzhou Skydroid Technology Co., Ltd.

I did not find a clearly identified corporate parent. Public corporate information instead suggests a privately controlled operating company rather than an obvious subsidiary of a larger technology group.

### How I approached the review

I used three layers of analysis.

First, I decompiled the application to identify endpoints, permissions, background services, telemetry objects, command handlers, SDKs, and firmware-update paths.

Second, I ran the application in a clean Android emulator with no real drone, account, or personal data attached. This allowed me to observe startup behaviour and loaded components without risking an aircraft.

Third, because production Android applications often block ordinary debugging and heap extraction, I created a separate sandbox-only debug build. It was signed with a test certificate and installed only in the emulator. This was used to capture memory and verify which modules and classes became active at runtime.

The original APK was never altered on a real controller or device.

### Finding 1: The app contains recurring cloud telemetry code

The most significant finding was a class called DroneStatusService.

It constructs a telemetry object with the following fields:

- Activated user ID
- Push-notification registration ID
- Drone serial number
- Latitude
- Longitude
- Height

The relevant application logic looks like this:

```
requestDroneStatus.setActivateUserId(
    loginInfo != null ? loginInfo.getId() : null
);

requestDroneStatus.setRegistrationId(
    dataRepository.getRegistrationId()
);

requestDroneStatus.setHeight(String.valueOf(0));

requestDroneStatus.setLatitude(
    String.valueOf(dAGps.a().getLatitude())
);

requestDroneStatus.setLongitude(
    String.valueOf(dAGps.a().getLongitude())
);

requestDroneStatus.setSn(dataRepository.getSn());
```

The client declares a telemetry endpoint:

```
http://api.skydroid.xin/yzDrone/droneStatus
```

The service schedules this status reporting at roughly ten-second intervals when the app is online and considers the drone connected.

That means the app is designed to associate a user-linked identifier, push identifier, aircraft serial number, and position data in a vendor API request.

The exact server-side retention, processing, sharing, and geographic storage location cannot be determined from the APK alone. But the client-side collection and intended transmission path are directly observable.

### Why this matters

A latitude and longitude pair is not abstract metadata when attached to a drone serial number and an account-linked identifier.

It can reveal where an aircraft is operating, where a pilot may be located, and recurring patterns of use. In some situations, it could expose sensitive sites, private property, industrial facilities, survey operations, agricultural land, or emergency-response activity.

A company may have legitimate operational reasons to collect telemetry, such as device activation, maintenance, safety support, fleet management, or loss recovery. But users should be told clearly:

- What is collected
- Whether collection is optional
- How often it is sent
- Which services receive it
- Where it is processed
- How long it is retained
- Who can access it
- How a user can disable or delete it

I could not locate a publicly indexed Skydroid Fly privacy notice or terms document that clearly explains these specific telemetry fields and flows.

That absence does not establish that no policy exists. It means I could not find one that gives users a practical explanation of this behaviour.

### Finding 2: The app includes a cloud-delivered command path

The next area was more safety-sensitive.

Skydroid Fly includes JPush, a push-notification platform. In the application code, a custom push-message receiver parses a message payload into a command object and posts it into the application’s event flow.

The command structure includes fields such as:

```
cmdId
cmdContent
```

The application recognises command values including:

```
RETURN
LOCK
UNLOCK
NFZ_ENABLE_FLY_LOCK
NFZ_DISABLED_FLY_LOCK
```

The RETURN command maps to the drone’s return-to-launch flight mode:

```
m.m().D(DAVehicleMode.COPTER_RTL, null);
```

This is an important nuance.

I am **not** claiming an attacker can send one of these commands. I did not test the vendor’s server-side authorization, JPush account controls, authentication model, or message-signing implementation. I did not send a command to a drone.

What the client code demonstrates is that the app has a route from a vendor-delivered push message to a local command handler, including command types with possible flight-safety consequences.

For a drone platform, that architecture should be treated as safety-critical.

### What a safer command design would look like

A cloud command that can cause a return-to-launch, lock, unlock, or geofence-related action should not depend only on a command string arriving from a notification channel.

A robust design should include:

```
Authenticated user or organisation
        ↓
Strict server-side authorization
        ↓
Short-lived, single-use command token
        ↓
Cryptographic command signature
        ↓
Timestamp and anti-replay check
        ↓
Explicit target-drone binding
        ↓
Visible pilot confirmation for non-emergency actions
        ↓
Immutable audit record
```

At minimum, the vendor should be able to demonstrate:

- Every command is authorized against the correct account and aircraft.
- Commands cannot be replayed.
- Commands expire quickly.
- Commands are cryptographically protected against modification.
- The app validates origin, timestamp, target device, and signature before acting.
- Sensitive actions create a clear event record visible to the pilot.
- A pilot can disable non-essential cloud command channels.
- Emergency paths are narrowly scoped and independently auditable.

### Finding 3: Sensitive endpoints were configured with HTTP

The hardcoded telemetry endpoint was configured using plain HTTP:

```
http://api.skydroid.xin/yzDrone/droneStatus
```

The application also referenced a firmware-update manifest over HTTP:

```
http://www.skydroid.xin/download/app/app-drone-firmware-update.json
```

Plain HTTP is not appropriate for telemetry, authentication-related operations, command-related flows, or firmware distribution metadata.

On an untrusted network, unencrypted traffic may be visible to network operators or attackers in a position to intercept traffic. Depending on the rest of the protocol, such traffic may also be vulnerable to modification.

The risks are different in severity:

FunctionPotential impact of HTTPTelemetryExposure of location, device identifiers, and usage patternsAccount flowsToken or credential exposure if improperly transmittedCommand metadataIncreased risk if integrity controls are incompleteFirmware manifestsUpdate redirection or tampering risk if signatures are absent or weak

I also observed API responses with permissive CORS headers such as:

```
Access-Control-Allow-Origin: *
Access-Control-Allow-Headers: Access-Token,Content-Type
Access-Control-Allow-Methods: GET, POST, OPTIONS
```

This alone is not a vulnerability. CORS controls browser behaviour, not native Android application access. It becomes relevant if sensitive endpoints accept requests without strong authentication and server-side authorization.

The corrective action is still straightforward: move all endpoints to HTTPS, enforce current TLS, validate certificates correctly, remove HTTP fallback paths, and protect firmware packages with modern cryptographic signatures.

### Finding 4: The runtime includes several third-party service layers

During controlled runtime observation, the app loaded components associated with:

- JPush, for push notifications
- Tencent Bugly, for crash reporting
- Baidu map and location services
- MAVLink and drone-control modules
- RTC and media-related components

The presence of an SDK is not proof of wrongdoing. Mobile applications routinely use third-party components.

But every extra service increases the number of parties and systems that may process identifiers, crash reports, device metadata, location-related data, or usage events. It also creates more dependencies that need patching, documentation, vendor review, and permission control.

For an ordinary shopping app, that may be a tolerable privacy trade-off.

For a ground-control app that may be used around active aircraft, it deserves a higher standard.

### Finding 5: Offline mode is useful, but should be clearer

The app contains an offline-mode path. Its internal logic appears to use an offline state to prevent certain telemetry and command-handling activities.

That is a useful control.

But users should not need to inspect decompiled Java code to understand whether offline mode really stops cloud communication, what capabilities it disables, or whether it affects safety functions.

A clear design would provide a visible offline status page stating:

```
Cloud telemetry: Disabled
Remote push commands: Disabled
Account synchronization: Disabled
Firmware update checks: Disabled
Local controller-to-drone link: Available
```

The app should also make the choice persistent, easy to verify, and easy to reverse when a user actually wants cloud features.

### What I would ask Skydroid to change

These are the practical fixes I requested.

1. Replace all HTTP API and update endpoints with HTTPS.
2. Enforce strict certificate validation and remove all plaintext fallbacks.
3. Publish a Skydroid Fly privacy notice that explicitly names:
4. Make cloud telemetry opt-in where it is not essential to safe operation.
5. Add a visible privacy and connectivity dashboard in the app.
6. Separate remote safety-critical commands from ordinary push notifications.
7. Add cryptographic signatures, expiry, anti-replay controls, target binding, authorization checks, and audit logs for remote commands.
8. Require pilot confirmation for non-emergency flight-affecting commands.
9. Sign firmware and update manifests using modern cryptographic signatures.
10. Publish a security contact, vulnerability-disclosure policy, and a documented response process.

### What drone users can do today

Until the vendor provides clearer answers, users can reduce their exposure.

- Use the app’s offline mode where it fits the flight workflow.
- Keep the controller offline or in airplane mode when cloud features are unnecessary.
- Use a trusted local connection for the drone link.
- Avoid sharing more permissions than necessary.
- Avoid installing APKs from third-party mirrors.
- Record the exact app version and APK source used for operational flights.
- Avoid testing cloud commands on an airborne or connected aircraft.
- Treat firmware updates as security-sensitive and obtain them only from verified sources.

### Closing thought

The purpose of this research is not to label a company as malicious or to create fear.

It is to make one point clearly: drone applications operate in a different category from ordinary mobile software.

When an app can link a user identity, a drone serial number, a location, a push channel, and command-related logic, transparency and secure engineering are not optional extras. They are part of flight safety.

Users deserve to know what leaves their controller.

Manufacturers deserve a chance to address findings responsibly.

And the drone ecosystem will be safer when both happen before a problem becomes an incident.

---

*Originally published on [LinkedIn](https://www.linkedin.com/pulse/i-reverse-engineered-drone-ground-control-app-because-afnan-k-salal-vt9vc) on 2 August 2026.*
