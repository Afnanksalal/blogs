---
title: "AVR, the ATmega32, and Why Every Pin Is Just a Bit"
date: 2024-07-29
description: "My notes on AVR microcontrollers and the ATmega32: memory layout, I/O registers, bit twiddling, delays, and the status register, written the way it clicked for me."
tags:
  - AVR
  - Microcontrollers
  - Embedded Systems
  - C Programming
  - ATmega32
---

My notes on AVR microcontrollers, mostly the ATmega32, written the way I'd explain it to a friend who knows some C and has never touched a chip.

## Microcontroller, not microprocessor

The first thing that confused me was the difference between a microcontroller and the processor in a laptop or phone. They sound like the same thing. They aren't.

A microprocessor is general purpose. It's a CPU that leans on external memory and I/O, and it's built to run whatever you throw at it. It has a lot of resources and it burns a lot of power.

A microcontroller is a small computer on one chip: CPU, RAM, ROM and I/O ports all packed together. It does one job. Think of a coffee maker that manages water temperature and brewing time and tells you when to refill. It doesn't need to run a browser. It needs to do that one thing forever on very little power.

The CPU fetches and runs instructions. RAM holds whatever the program is working on right now. ROM holds the program itself. The I/O ports are how the chip reads sensors and drives things like LEDs and motors. Having all of that on one chip means fewer parts and a simpler board, which is why these things end up in cheap, tiny devices.

## Where AVR comes from

AVR was designed in the mid-1990s by two Norwegian students, Alf-Egil Bogen and Vegard Wollan, and Atmel picked it up. It's a RISC architecture with a small instruction set that runs efficiently, and it got popular fast.

The name is supposedly Advanced Virtual RISC, but it's also Alf and Vegard's RISC. I like the second one more.

The family split into a few lines. Classic AVR is the original middle ground. Mega AVR has more memory, more peripherals and more power. Tiny AVR is small and frugal, for battery stuff. Then there are special purpose chips for things like USB, LCD control and Ethernet.

## The ATmega32

The ATmega32 sits in the Mega line. It's an 8-bit chip, and this is what you get:

- an 8-bit AVR RISC CPU
- 32 KB of flash for your program, which survives power off
- 2 KB of SRAM for variables while the program runs, gone when power goes
- 1 KB of EEPROM for things that must survive a power cycle, like settings and calibration values
- four 8-bit I/O ports: PORTA, PORTB, PORTC, PORTD
- three timers/counters for measuring intervals, generating delays and counting events
- an 8-channel 10-bit ADC so it can read analog sensors like temperature or light and turn them into numbers

2 KB of RAM. That number made me reconsider every variable I've ever declared carelessly.

### Inside it

Here's the simplified block diagram I kept coming back to:

```
+---------------------+
|     Environment     |
+-----+---------------+
      | Data Bus (8-bit)
      v
+-----+--------------------------------------+
|     |                                      |
| CPU |-------->  Program Memory (Flash)     |
|     |                                      |
+-----+--------------------------------------+
      ^
      | Address Bus (16-bit for Program Memory)
      |
      v
+-----+---------------------+     +---------------------+
| GPRs |     I/O Registers  |     |       SRAM          |
|      |                    |     |                     |
+-----+---------------------+     +---------------------+
      ^                     ^
      | Address Bus (16-bit for Data Memory)
      |
+--------+
| EEPROM |
+--------+
```

The CPU pulls instructions out of flash and runs them. Data memory has three parts. There are 32 general purpose registers, R0 to R31, each 8 bits, living inside the CPU so they're fast. There are I/O registers, which are basically control panels for the peripherals: write to them to configure ports, timers and the ADC, read them to see what's going on. And there's SRAM for your variables and temporary data.

EEPROM sits off to the side for persistent data. The buses tie it all together: the data bus carries the actual values, the address bus says which location you mean.

The part that made things click for me is that all of data memory is one address space, even though it's physically different stuff:

```
+-----------------------+  0x0000  (Lowest Address)
| General Purpose Registers |
+-----------------------+  0x0020
|       I/O Registers       |
+-----------------------+  0x0060
|          SRAM             |
+-----------------------+  0x085F  (Highest Address)
```

So the CPU treats registers, I/O registers and SRAM as one block of addresses. A hardware register is just an address you write to. Once I got that, "configure the port" stopped sounding like magic.

## Programming it in C

You can write AVR code in assembly and control every instruction. Most people use C. It's easier to read and debug, the code can move to other microcontrollers with some changes, and you get loops and functions instead of hand-rolling everything.

Data types matter more here than on a PC because memory is tiny. On AVR they look like this:

| Data Type        | Description                                        | Size (bits) | Range                                            |
|-------------------|----------------------------------------------------|------------|--------------------------------------------------|
| `char`           | Signed character                                    | 8           | -128 to 127                                    |
| `unsigned char` | Unsigned character                                  | 8           | 0 to 255                                         |
| `int`            | Signed integer                                     | 16          | -32,768 to 32,767                                |
| `unsigned int`   | Unsigned integer                                  | 16          | 0 to 65,535                                      |
| `long`           | Signed long integer                                | 32          | -2,147,483,648 to 2,147,483,647                |
| `unsigned long`  | Unsigned long integer                              | 32          | 0 to 4,294,967,295                             |
| `float`         | Single-precision floating-point number             | 32          | Approximately 1.17549 x 10^-38 to 3.40282 x 10^38 |

Note that `int` is 16 bits here. If you come from desktop C and assume 32, you will get burned by overflow at some point.

### Delays

Timing is everywhere in embedded code, and there are three ways to wait.

The dumb way is a loop that does nothing:

```c
for (unsigned int i = 0; i < delay_count; i++) {
    // No operation (just looping)
}
```

How long that takes depends on the clock frequency and on what the compiler does with it. An optimizer can look at an empty loop and decide it doesn't need to exist.

The better way is the AVR libc delay functions:

```c
#include <util/delay.h> // Include the delay library

_delay_ms(1000); // Delay for 1 second (1000 milliseconds)
```

These are more accurate than a loop, though the names and availability can differ between compilers.

The proper way is the built-in timers with interrupts. That gives the most precise timing, but you have to understand timer configuration and interrupt handling first, which is a topic on its own.

## Talking to pins

Each ATmega32 port has three registers, and this is the core of the whole thing.

DDRx is the data direction register. Each bit decides whether its pin is an output (1) or an input (0).

PORTx is the data register. For an output pin, writing a bit sets the pin high or low.

PINx reflects the actual voltage on the pins, whatever their direction. When you want to know what an input pin is seeing, you read PINx.

Here's blinking an LED on Port B:

```c
#include <avr/io.h> // Include the AVR I/O library

int main(void) {
    // Configure PB0 (Pin 0 of Port B) as an output
    DDRB |= (1 << PB0); 

    while (1) { // Create an infinite loop for continuous blinking
        // Turn the LED on
        PORTB |= (1 << PB0);

        // Wait for a short period (using a delay loop or function)
        for (unsigned int i = 0; i < delay_count; i++);

        // Turn the LED off
        PORTB &= ~(1 << PB0); 

        // Wait for a short period
        for (unsigned int i = 0; i < delay_count; i++);
    }

    return 0; 
}
```

`DDRB |= (1 << PB0);` makes PB0 an output. `PORTB |= (1 << PB0);` drives it high and the LED turns on. `PORTB &= ~(1 << PB0);` clears it and the LED turns off. The loops in between are the blink.

That's it. Blinking an LED is setting one bit, waiting, and clearing it.

## Bit manipulation

Since everything is a register and every pin is a bit, you spend your life with C's bitwise operators.

| Operator | Description                                                                 | Example     |
|----------|-----------------------------------------------------------------------------|-------------|
| `&`      | Bitwise AND: Returns 1 if both corresponding bits are 1, otherwise 0.      | `a & b`     |
| `\|`     | Bitwise OR: Returns 1 if at least one of the corresponding bits is 1.       | `a \| b`    |
| `^`      | Bitwise XOR (exclusive OR): Returns 1 if only one of the corresponding bits is 1. | `a ^ b`    |
| `~`      | Bitwise NOT (one's complement): Inverts all the bits of an operand.          | `~a`       |

Each of `&`, `|` and `^` has a compound form, so `a |= b` is `a = a | b`. Then there are the shifts: `<<` moves bits left and fills with 0s, `>>` moves them right and fills with 0s or the sign bit. Shifting is multiplying or dividing by powers of two, and `1 << n` is how you build a mask for pin n.

The idioms you'll write a thousand times: `|=` with a mask to set a bit, `&= ~mask` to clear it, `^=` to flip it. Here's two LEDs on Port B toggling independently:

```c
#include <avr/io.h>

int main(void) {
    // Configure all pins of Port B as outputs
    DDRB = 0xFF; 

    while (1) {
        // Toggle PB0 (Pin 0)
        PORTB ^= (1 << PB0);

        // Toggle PB7 (Pin 7)
        PORTB ^= (1 << PB7);

        // Introduce a delay (using a loop or delay function)
    }

    return 0; 
}
```

`DDRB = 0xFF;` makes all eight pins outputs. Each `^=` flips one pin and leaves the others alone. The delay sets the blink rate.

## Number formats

You'll be juggling binary, hex, decimal and ASCII constantly. Hex is just a compact way to write binary, and ASCII is the table that maps characters to numbers.

Packed BCD stores two decimal digits in one byte, one per nibble. To turn it into ASCII, split out the two digits and add 0x30 (48) to each. To go back, subtract 0x30 from each ASCII digit and pack the two values into one byte again. Converting binary or hex to decimal is the usual thing: multiply each digit by its power of 2 or 16 and add it all up.

None of this is hard. It just shows up everywhere: datasheets, debugging, sending readable output to another device.

## Sending data one bit at a time

Serial communication lets a microcontroller talk to other devices with very few pins. AVR chips have a dedicated USART peripheral for this, which is what you'd normally use. You can also do it in software, which gives you full control over bit timing and order and lets you invent your own protocol.

Here's a software version that pushes a byte out of one pin, least significant bit first:

```c
#include <avr/io.h>

// Define a pin for serial data output
#define SERIAL_DATA_PIN PB0

void serial_transmit_bit(uint8_t bit) {
    // Set the data pin to the desired bit value
    if (bit) {
        PORTB |= (1 << SERIAL_DATA_PIN);
    } else {
        PORTB &= ~(1 << SERIAL_DATA_PIN);
    }

    // Introduce a delay for bit timing
    for (uint16_t i = 0; i < bit_delay_count; i++);
}

void serial_transmit_byte(uint8_t byte) {
    // Transmit each bit of the byte, starting with the LSB
    for (uint8_t i = 0; i < 8; i++) {
        serial_transmit_bit((byte >> i) & 1);
    }
}

int main(void) {
    // Configure the data pin as an output
    DDRB |= (1 << SERIAL_DATA_PIN);

    while (1) {
        // Example: Transmit the letter 'A' (ASCII 0x41)
        serial_transmit_byte(0x41);

        // Introduce a delay between transmissions
    }

    return 0;
}
```

`(byte >> i) & 1` pulls out bit i. Everything else is the same set and clear from the LED example, plus a wait.

## Which memory to put things in

SRAM is volatile and holds variables, the call stack and other temporary data. EEPROM survives power off and is for settings and calibration values. Flash holds the program and can also hold constant data. With 2 KB of SRAM, knowing what can live in flash instead is worth it.

## The status register

SREG is an 8-bit register that records what happened after the last arithmetic or logic operation:

```
Bit: 7   6   5   4   3   2   1   0
     I   T   H   S   V   N   Z   C
```

C is carry out of the MSB. Z means the result was zero. N means it was negative. V is signed overflow. S is the sign, N XOR V. H is a carry from bit 3 to bit 4, which is there for BCD arithmetic. T is a spare bit used to hold a bit during bit operations. I is the global interrupt enable.

Branch instructions read these flags, and that's how the chip makes decisions:

```assembly
BRCC label  ; Branch to 'label' if the Carry flag (C) is clear (0)
```

Every `if` you write in C turns into something like this.

## The program counter

The PC holds the address of the next instruction. It increments after each fetch, so the program runs in order until a branch changes it. Its width sets how much program memory the chip can address.

That's the loop the whole chip lives in: fetch from wherever the PC points, run it, update some flags, maybe branch, repeat.
