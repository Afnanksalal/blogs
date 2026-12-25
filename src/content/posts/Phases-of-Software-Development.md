---
title: "Software Engineering Is Mostly Everything Except the Code"
date: 2024-07-28
description: "How I understand the software development life cycle: why build-and-fix stopped working, what each phase is for, and how the usual models differ."
tags:
  - Software Engineering
  - Software Development
  - Life Cycle Models
  - SDLC
---

Software engineering sounds like a fancy name for writing code. It isn't. It's applying an engineering process to the whole life of a piece of software: deciding whether to build it, figuring out what it should do, designing it, writing it, testing it, and keeping it alive afterwards. The code is one phase out of several.

The pitch is practical. A process makes results predictable, catches bugs while they're still cheap, lets you estimate cost and track progress, and leaves you with software someone can still change years later. It also assumes requirements will change and that developers, testers, clients and project managers need to keep talking to each other.

## Why build and fix stopped working

Early on, people mostly did "build and fix", also called "code and fix". Write some code with no real plan, run it, fix whatever breaks, repeat.

For small stuff, honestly, it's fine. The problems show up as things get bigger. With no design up front, the code turns into a mess that's hard to read and full of bugs, so maintaining it is miserable. Since you only react to errors as they appear, nobody can say when the project will be done or what it will cost. And on a large, complex project it just falls apart, because those need structure.

Design techniques grew out of that pain, roughly in this order:

- Control flow based design focused on program logic and how execution moves, drawn as flowcharts. Fine for small programs, but not modular enough for big ones.
- Data structure oriented design built the program around how the data is organized. Jackson's Structured Programming is the example here. Modularity got better.
- Data flow oriented design treated the system as a network of processes passing data around, drawn as Data Flow Diagrams. Easier to understand what the system does and to talk about it with other developers.
- Object-oriented design made objects that bundle data and behaviour the main unit.

The way I think of that last jump: control flow design is about how the program runs, object-oriented design is about what the program works on and how those things interact. Objects can be reused elsewhere, even in other projects. A change usually stays inside one object instead of rippling everywhere. And objects map to real-world things, so the design is easier to reason about.

## Process vs life cycle model

These two terms got mixed up in my head for a while.

A software process is the set of activities, methods, tools and deliverables you use to design, build, ship and maintain software. Activities are the tasks, methods are how you do them, tools support and automate them, and deliverables are what comes out: documents, code, test results.

A life cycle model is a specific version of a process, usually drawn as a diagram, that says which phases exist and in what order. So the process is the broad idea, and the model is one concrete arrangement of it. Waterfall is a model. "We have a process" is not.

The phases most models share are below.

## Feasibility study

Before building anything, you check whether the project is worth doing at all. This is where you catch risks early, avoid sinking time and money into something doomed, and make sure everyone agrees on what the goals are.

There are a few angles to it. Economic: what will development, deployment and maintenance cost, what's the return, and is it justifiable? Technical: do we have the hardware, software, infrastructure and skills, are the technologies mature enough, or do we need to outsource? Operational: will the intended users actually use it, does it fit existing systems and processes, can we train and support people? Legal: copyright and IP issues, data privacy, licensing and contracts. Schedule: is the timeline realistic, and are there outside dependencies that could wreck it?

The actual work is unglamorous. Gather information, analyse it from those angles, write a feasibility report with findings, recommendations and risks, and then stakeholders decide whether to go ahead, change the plan, or kill it.

## Requirement analysis

This is figuring out what the stakeholders actually need and what constraints there are, then writing it down and managing it. Everything after this phase depends on it, so if it's wrong, everything after is wrong too.

It's also the hardest phase to get right, in my opinion. Users often can't say clearly what they need. Different stakeholders want conflicting things. And requirements keep growing during development (scope creep), which wrecks timelines and budgets.

What helps: listen properly and ask clarifying questions. Build prototypes so people can react to something real instead of describing it in the abstract. Gather requirements in rounds instead of once. Rank requirements by business value and negotiate trade-offs with stakeholders when they conflict.

The usual ways to collect requirements are interviews, workshops, use cases that describe how a user interacts with the system to reach a goal, and prototypes. The process goes elicitation (collect raw requirements), analysis (understand and structure them), specification (write them up clearly), validation (check they're complete, consistent and actually what stakeholders want), and then managing changes for the rest of the project.

The output is the Software Requirement Specification, the SRS. It's a detailed description of the system and works as a contract between stakeholders and developers. It covers three things:

- functional requirements: what the system does
- non-functional requirements: performance, security, usability, maintainability
- constraints: technical limits, regulatory compliance, that kind of thing

## Design

Design is the blueprint between requirements and code. It gives developers a plan to follow, makes the system more likely to be reliable and maintainable and able to scale, and gives everyone a shared picture to talk about.

There are two levels. System design, or high-level design, is the overall architecture: the major components and how they relate, data structures, databases and data flow, the hardware and software platforms, and modules with clear interfaces. It produces an architecture document, database design and interface specs. Detailed design, or low-level design, goes inside each module: its algorithms, data structures, logic and user interface. It produces module specs, data models and UI prototypes.

The principles are the usual list: modularity, abstraction, encapsulation, inheritance, polymorphism. Modularity is the one that matters most to me, because pieces you can build and test separately are pieces you can actually reason about. For drawing it all out there's UML, flowcharts, DFDs, and entity-relationship diagrams for databases.

## Implementation

This is the part most people picture when they hear "software development": writing the code in whatever language you picked, following the design. It also includes unit testing each module on its own and integrating the modules so they work together as one system.

Code quality matters here because readable code is cheaper to maintain, less buggy, and usually faster. Code reviews, a shared coding standard for formatting, naming and documentation, and test-driven development (write the test first, then the code) all push quality up.

Picking a language comes down to what the project needs (performance, platform, existing codebase), what the team already knows, and keeping an eye on where the industry is going.

## Testing

Testing is how you find defects and check that the software meets its requirements and quality standards, so people can trust it.

| Level           | Description                                                                           | Conducted By             |
|-----------------|------------------------------------------------------------------------------------|--------------------------|
| Unit Testing    | Testing individual modules or components in isolation.                               | Developers                 |
| Integration Testing | Testing the interaction between different modules to ensure they work together.    | Developers                 |
| System Testing   | Testing the entire software system as a whole to verify its functionality.            | Independent testing team |
| Acceptance Testing | Conducted by the client or end-users to determine if the software meets their needs. | Client or end-users        |

Functional testing checks that it does what it's supposed to. Non-functional testing checks performance, security, usability and reliability.

Black-box testing treats the code as a closed box and only looks at inputs and outputs. White-box testing uses knowledge of the code, so you can deliberately hit every path and condition. Gray-box is a mix. Anything repetitive or complex is worth automating with testing tools and frameworks.

## Maintenance

Once the software is deployed, everything you do to it counts as maintenance: fixing it, changing it, supporting it. This is what keeps it useful as user needs and the business change.

There are four kinds. Corrective is fixing bugs found after release. Adaptive is changing the software for a new environment, like new hardware. Perfective is improving features, performance or usability based on feedback or new needs. Preventive is changing things now so they don't break later and are easier to maintain.

The hard parts are legacy code someone else wrote long ago, changes that break unrelated parts of the system, and the regression testing needed to make sure a fix didn't introduce new bugs. Up-to-date documentation, version control so you can see changes and roll back, and regression testing after every change are what keep it under control.

## The models

### Waterfall

Every phase runs once, in order, no going back:

```
[Feasibility Study] -> [Requirement Analysis] -> [Design] -> [Implementation] -> [Testing] -> [Deployment] -> [Maintenance] 
```

It's simple and every stage has clear deliverables. The catch is that requirements are frozen early and feedback only comes at the end, so if something was misunderstood you find out late and pay a lot to fix it.

### Iterative

You build in cycles, and each cycle produces a working version with more features:

```
[Initial Planning] -> [Iteration 1] -> [Iteration 2] -> ... -> [Iteration N] -> [Deployment] -> [Maintenance]
                 ^              ^              ^
                 |--------------|--------------|
                     Feedback and Refinement
```

It handles changing requirements and gets feedback early. It needs good planning and management or the iterations get out of hand.

### Prototyping

You build a rough working model early just to pin down what people actually want:

```
[Requirement Gathering] -> [Quick Design] -> [Prototype Development] -> [Prototype Evaluation]
                                                 ^                   |
                                                 |-------------------|
                                                    User Feedback
```

People react much better to something they can click than to a document, so misunderstandings get caught before the real build. The risk is scope creep: users see the prototype and keep asking for more if nobody manages expectations.

### Spiral

Iterative development with risk analysis built into every loop:

```
 [Planning]             [Risk Analysis]            [Prototyping]            [Evaluation]
     ^                       ^                       ^                       |
     |-----------------------|-----------------------|-----------------------|
                         Spiral Cycles
```

Good for large, complex, high-risk projects, and it stays flexible. It needs an experienced team and can get heavy on documentation.

### Agile

Agile is less a diagram and more a set of values:

- Individuals and interactions over processes and tools.
- Working software over comprehensive documentation.
- Customer collaboration over contract negotiation.
- Responding to change over following a plan.

You ship in small increments, adapt as requirements change, and collaborate a lot. It needs an experienced, self-organizing team, and the light upfront documentation can lead to misunderstandings.

None of these is the right one in general. You pick based on the project: how stable the requirements are, how big and risky it is, and how experienced the team is. The phases stay the same. The models only change how often you go through them and in what order.
