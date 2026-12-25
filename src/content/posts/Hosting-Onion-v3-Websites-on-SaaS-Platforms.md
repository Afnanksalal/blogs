---
title: "Putting a .onion Site on Koyeb and Render"
date: 2025-04-07
description: "Running a Tor v3 onion service inside a Docker container on a SaaS host, with a vanity address from mkp224o, and what to watch out for."
tags:
  - Tor
  - Onion v3
  - Hidden Services
  - SaaS
  - Koyeb
  - Render
  - Security
---

The usual way to host an onion site is to set up a server, install Tor, edit `torrc` and babysit it. I'd rather skip the server part and just throw it at a SaaS platform like Koyeb or Render as a Docker container.

That works. There are a few catches.

## Quick Tor refresher

Tor routes your traffic through a chain of volunteer relays, encrypting it along the way, so nobody watching the network can easily tell who's talking to whom. Onion services (they used to be called hidden services) flip that around: you host something that's only reachable through Tor. There's no public IP or domain. The `.onion` address is derived from the service's public key, which makes it much harder to censor or trace back to you.

## Why v3

v2 addresses are dead. The Tor Project deprecated them in October 2021, and they had real problems, collision attacks included.

v3 addresses are 56 characters long, something like `exampleabc123defghi456jklmno789pqrstu012vwxyz.onion`. That gives you 2<sup>224</sup> possible addresses, so collisions stop being a realistic worry. Under the hood it's Curve25519, SHA3 and Ed25519, and the address carries a checksum to keep it honest. When someone pastes it into Tor Browser, Tor does its rendezvous dance and connects them to your service.

They're not exactly memorable though. That's what vanity addresses are for, and that's where `mkp224o` comes in.

## The annoying parts of doing this on SaaS

Most platforms don't ship Tor, so you install it yourself inside the container. Your site listens on an internal port like `127.0.0.1:8080`, and the platform has opinions about ports. The keys live in `/var/lib/tor/onion_service/`, and some platforms don't let you persist or even poke at the filesystem much. And you need Tor's logs somewhere you can actually read them, otherwise you're guessing whether it's working.

Docker solves most of that in one go. Here's the Dockerfile:

```dockerfile
# Use a minimal base image with Tor and Nginx pre-installed
FROM ubuntu:22.04

# Set environment variables to avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install necessary packages: Tor, Nginx, build tools, libsodium-dev, and Python for the dummy server
RUN apt-get update && \
    apt-get install -y tor nginx curl build-essential libssl-dev git autoconf automake libtool libsodium-dev python3 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Clone and build mkp224o for generating vanity .onion addresses
RUN git clone https://github.com/cathugger/mkp224o.git /mkp224o && \
    cd /mkp224o && \
    ./autogen.sh && \
    ./configure && \
    make

# Copy the static website files into the container
COPY ./static /var/www/html/

# Configure Nginx to serve the static website
RUN echo "server { \
            listen 127.0.0.1:8080; \
            root /var/www/html; \
            index index.html; \
            location / { try_files \$uri \$uri/ =404; } \
        }" > /etc/nginx/sites-available/default && \
    ln -sf /etc/nginx/sites-available/default /etc/nginx/sites-enabled/default

# Generate a single custom vanity .onion address using mkp224o
RUN mkdir -p /var/lib/tor/onion_service && \
    /mkp224o/mkp224o -d /var/lib/tor/onion_service -T 3 -n 1 yourpatternhere && \
    chmod -R 700 /var/lib/tor/onion_service

# Fix ownership of the onion_service directory for the debian-tor user
RUN chown -R debian-tor:debian-tor /var/lib/tor/onion_service

# Configure Tor to expose the Onion Service and log to a file
RUN echo "HiddenServiceDir /var/lib/tor/onion_service/ \n\
          HiddenServicePort 80 127.0.0.1:8080 \n\
          Log notice file /var/log/tor/log" >> /etc/tor/torrc

# Create the Tor log directory and file, and fix ownership/permissions
RUN mkdir -p /var/log/tor && \
    touch /var/log/tor/log && \
    chown -R debian-tor:debian-tor /var/log/tor && \
    chmod -R 640 /var/log/tor/log

# Create a dummy HTML file for the fallback server
RUN mkdir -p /var/www/dummy && \
    echo "<html><body><h1>This is a dummy server. The real service might not be running.</h1></body></html>" > /var/www/dummy/index.html

# Expose the Onion Service hostname to the host machine
VOLUME /var/lib/tor/onion_service

# Start Nginx, Tor, and the dummy server when the container starts
CMD service nginx start && \
    service tor start && \
    echo "Your .onion address is:" && \
    cat /var/lib/tor/onion_service/hostname && \
    (cd /var/www/dummy && python3 -m http.server 8081) & \
    tail -f /var/log/tor/log
```

## What's going on in there

It's Ubuntu 22.04 with Tor, Nginx and `libsodium-dev` (which `mkp224o` needs to build). Nginx serves whatever's in `./static` on `127.0.0.1:8080`, and that port is never exposed to the outside world directly.

`mkp224o` grinds out a keypair whose address starts with `yourpatternhere`. Be warned: this is brute force. Longer prefixes take much longer and eat CPU, and since it runs at build time your deploys get slow. If you don't care about a pretty address, drop the mkp224o steps and generate a normal key with `tor --keygen HiddenServiceDir /var/lib/tor/onion_service/` instead.

The directory gets `chmod 700` and handed to `debian-tor`, so the Tor user can actually read its own keys.

The line in `torrc` that matters is `HiddenServicePort 80 127.0.0.1:8080`. That maps port 80 on the Tor side to Nginx inside the container. Tor also logs to `/var/log/tor/log`.

The dummy Python server on 8081 is a fallback page, and also the thing the platform can see as a listening port. More on that below.

`CMD` starts Nginx and Tor, prints your onion address to the console, starts the dummy server in the background, and then tails the Tor log forever so the container doesn't exit.

The `VOLUME` line is the big gotcha. Your onion address is your private key. If the platform doesn't persist volumes, every restart or redeploy gives you a brand new key and a brand new address, and your old link is gone. Check this before you pick a platform.

## Koyeb

Koyeb deploys Docker images directly. Make an account, create an app, pick "Docker Image" as the deployment method and point it at the image you built. It usually detects exposed ports on its own. If it doesn't, give it `8081` for the dummy server.

You can't expose Tor's port directly, and you don't need to. Tor handles the outside connections on its own.

## Render

Render wants a Git repo. Create a web service, connect the repo with the Dockerfile and your `static` folder, set the Dockerfile path, name, region and instance type, and deploy. It builds the image for you.

## Security, the short version

Tor hides where your server is. It doesn't make your website secure. If your site has an XSS hole, it has an XSS hole over Tor too.

So do the boring stuff. Validate input, encode output, set a proper Content Security Policy, and turn off anything you don't use. HTTPS on top of Tor still adds integrity, and you can use a self-signed cert. Let's Encrypt wants a real domain, which kind of defeats the point of an onion site.

On the server side: keep Tor and Nginx updated, run things with the least privilege you can get away with, and don't open ports you don't need. You don't need 80 or 443 open at all, since everything comes in through Tor. If there's SSH, use keys only, or better, turn it off at the Dockerfile or platform level.

For Tor itself, make sure you're only on `HiddenServiceVersion 3`, and actually read the logs. If you only want a handful of people to reach the service, look into `HiddenServiceAuthorizeClient` for client authorization.

None of this makes you invisible. Tor gives you anonymity, and the rest is still on you. The two things I'd check first on any platform are whether it keeps your key across restarts and whether you can see Tor's logs. Get those right and the Dockerfile does most of the work.
