---
title: "I Tried Writing an OS on Alpine and Mostly Wrote a Toolchain"
date: 2025-04-24
description: "Building a tiny kernel inside QEMU inside an Alpine VM inside Windows. The kernel was easy. The cross-compiler and GRUB were not."
tags:
  - OSDev
  - Alpine
  - GRUB
  - Bare-Metal
  - Virtualization
  - Cross-Compilation
  - i386-elf
---

I wanted to write an operating system from scratch. Small one. Boot, print something, feel smart.

Most people start with one VM. I put a bare Alpine Linux VM on my Windows machine, and then ran QEMU inside Alpine. A VM inside a VM. I still don't fully know why. Maybe I thought it'd feel closer to embedded work. Maybe I just wanted to suffer. Either way, debugging across that many layers got old fast.

## Alpine gives you nothing

The first time you see the Alpine console you understand what "minimal" means to these people. There's barely anything there.

Want to compile C? `apk add gcc`. Want to assemble something? Go hunting for binutils. GRUB was installed, technically, but it was a skeleton missing the parts you need to actually build a bootable image.

So I spent a lot of time searching Alpine's packages, chasing build dependencies, and learning more about `musl` than I planned to. Then came 32-bit compilation with `gcc -m32` on a system that really wants to be 64-bit. I basically lived on the Alpine Wiki and the Alpine Packages Search. A lot of my error messages only made sense after reading the wiki, and the package search was the only way to figure out which package and version I actually needed on a rolling release.

## Building a cross-compiler because musl said no

Alpine uses `musl` instead of glibc. That's great for small static binaries. It's not great when you're targeting bare-metal x86 with the GRUB Multiboot spec, because musl changes assumptions about linking, system calls and how executables are laid out in memory.

The fix is the classic OSDev rite of passage: build your own `i386-elf` cross-compiler from source.

That meant downloading the binutils source, configuring it with `--target=i686-elf`, and waiting. Then downloading GCC, configuring it with `--target=i686-elf --disable-libssp --without-headers`, and waiting much longer.

The first attempts failed in every way you can imagine. Missing dependencies, wrong flags, linker errors. Fix one thing, rebuild, wait, new error. Repeat.

When `i686-elf-gcc` and `i686-elf-ld` finally ran without spitting out a wall of errors, it didn't feel like winning. It felt like surviving. Newlib was in the mix too for the C library side, which worked but added its own pile of complexity. The [GNU toolchain documentation](https://www.gnu.org/software/binutils/) and [GCC documentation](https://gcc.gnu.org/onlinedocs/) helped, when I could understand them. They're about as complicated as the problem.

## Then GRUB

Alpine's GRUB didn't have the `i386-pc` modules, which you need to make a bootable ISO. I have seen this error enough times that I could recite it:

```sh
grub-mkrescue: error: /usr/lib/grub/i386-pc not found
```

So I compiled GRUB itself from source too. More autoconf options, more dependency fights, more docs that were either outdated or half missing, and a lot of Stack Overflow.

Eventually the `.mod` files showed up in `/usr/local/lib/grub/i386-pc`, and `grub-mkrescue` finally ran without complaining. I'm not proud of how happy that made me.

## The X

The actual boot code was tiny on purpose. Load the kernel into memory, write an `'X'` to the top left corner of the screen by poking VGA video memory directly, then jump to `kernel_main`.

I didn't expect it to work.

It worked.

QEMU booted, there was the `'X'`, and then "Hello from kernel!" right after it. After all those hours of fighting compilers, seeing one character on the screen felt ridiculous and amazing at the same time. Nothing between me and the machine.

## What I'd tell myself before starting

Don't use Alpine for OSDev unless you want the hard mode. It's a fine distro. It's just not where a beginner should be building a kernel from scratch.

The kernel isn't the hard part. The toolchain is. Kernel panics I can deal with. Compiler errors are the actual enemy.

Skip the nested VMs. One layer is plenty to debug.

Compiling GRUB from source builds character, and possibly trauma.

And yeah, the 'X' was worth it.
