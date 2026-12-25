---
title: "DS-ViRe: What If AI Could Actually Read a Datasheet Like an Engineer?"
date: 2026-08-13
description: "How a 5-hour Push to Prod hackathon build turned into a figure-level retrieval and evidence system for semiconductor datasheets."
tags:
  - DS-ViRe
  - Tokito
  - EDA
  - Multimodal RAG
  - Information Retrieval
  - Computer Vision
  - PCB Design
  - Open Source
---

![Tokito DS-ViRe](/posts/ds-vire/cover.jpg)

*How a 5-hour Push to Prod hackathon build turned into a figure-level retrieval and evidence system for semiconductor datasheets.*

Most AI systems are pretty good at reading documents.

Semiconductor datasheets have a small problem with that.

Sometimes the answer isn't a sentence.

Sometimes it's a pinout.

Sometimes it's a timing diagram, a characteristic curve, an application circuit, a package drawing, or a pin-function table where one tiny suffix determines whether you're even looking at the right component.

An engineer doesn't really "read" a datasheet the same way we read an article.

We jump around.

We look for the exact package.

We recognize a pinout before reading its caption.

We connect information from a pin-function table with a drawing several pages away.

We know that TPS5430DDAR and TPS5430DR might belong to the same family while still being materially different things to a PCB design.

So we started asking a slightly different question:

**What would it take for AI to read a datasheet more like an engineer?**

That question became **DS-ViRe, Datasheet Visual Retrieval**.

And weirdly enough, it started with a 5-hour hackathon.

---

### It was supposed to be one small part of Tokito

We had already been building Tokito for months.

Tokito is the AI-first PCB and schematic design platform we're building.

One of the workflows we wanted sounds pretty simple when written down:

**Component → Datasheet → Understand it → Generate a usable schematic symbol**

The reality is obviously more complicated.

During **Push to Prod**, we decided to attack one part of that problem:

**How do we reliably give an AI the right information from a semiconductor datasheet?**

We had around 5 hours.

So naturally, we chose a problem involving PDFs, computer vision, retrieval, electronics, provenance and LLMs.

The first answer seemed obvious.

RAG.

---

## RAG works great until the answer is a drawing

A typical document RAG pipeline looks something like:

**PDF → Text extraction → Chunking → Embeddings → Retrieval → LLM**

This works surprisingly well for a lot of documents.

Then you open a semiconductor datasheet.

You ask:

> What's the pinout?

And the answer is literally a drawing.

You ask:

> What happens between these two signals?

The answer might be a timing diagram.

You ask:

> How does this behave around 2A?

The answer might be a curve.

You ask:

> What's the recommended implementation?

The answer might be an application circuit.

OCR can recover words from these things.

But an engineer doesn't see a bag of words.

They see structure.

The location of a label matters.

The pin number beside it matters.

The line connecting two blocks matters.

The axes of a graph matter.

The package variant in the caption matters.

So flattening everything into text chunks felt like throwing away part of the document before asking the model to understand it.

That pushed us toward visual document retrieval.

---

### But retrieving the page wasn't enough either

Visual document retrieval isn't new.

Research around systems such as ColPali, ColQwen, DSE and ViDoRe has already shown that treating document pages visually can preserve information that text-only pipelines lose.

That got us much closer.

But there was still something bothering us.

Imagine asking:

> Show me the LQFP100 pinout.

and getting:

> Page 42.

Technically correct.

Still not really what you wanted.

A page can contain multiple tables, figures, captions, notes and unrelated information.

The actual retrieval target for an engineer is often smaller.

**The figure.**

So instead of thinking:

**Query → Text chunk**

or:

**Query → Page**

we started thinking:

**Query → Datasheet → Page → Region → Evidence**

That became the basic idea behind DS-ViRe.

---

## DS-ViRe

DS-ViRe stands for **Datasheet Visual Retrieval**.

At its core, DS-ViRe treats engineering figures and tables as first-class retrieval objects.

A region can represent things such as:

- pinout
- package drawing
- timing diagram
- characteristic curve
- block diagram
- application circuit
- table
- other engineering evidence

Instead of handing an agent an entire PDF and saying "good luck", we can return a bounded region from an exact document.

But while building it, we realized retrieval itself was only half of the problem.

Finding something that *looks right* isn't the same thing as proving where it came from.

That's where DS-ViRe started becoming something more interesting than visual search.

---

### From retrieval to evidence

Imagine the retrieval model returns:

**score = 0.97**

Nice.

What does 0.97 mean?

97% probability that it's the correct pinout?

97% visual similarity?

97% retrieval confidence?

97% confidence that we have the correct component?

Those aren't remotely the same thing.

And once another AI is consuming that output, ambiguous confidence gets dangerous quickly.

A model sees 0.97.

A developer sees 0.97.

A UI shows 97%.

Suddenly a similarity score has somehow transformed into engineering truth.

We didn't want that.

So DS-ViRe gradually became an **evidence boundary** rather than just a retrieval layer.

![DS-ViRe pipeline: datasheet PDF, strict PDF boundary, identity and package grounding, page rendering, region proposals, hybrid retrieval (BM25, dense, RRF, MaxSim), verification, typed EvidenceBundle.](/posts/ds-vire/1.jpg)

A simplified version of the current pipeline is:

**PDF → Strict PDF boundary → Identity grounding → Rendering → Region proposals → Hybrid retrieval → Verification → Typed EvidenceBundle**

The important part is the last word.

Evidence.

---

## What does evidence mean here?

A DS-ViRe result isn't supposed to be:

> Here's probably the pinout.

An evidence region carries information closer to:

- exact datasheet identity
- datasheet SHA-256
- manufacturer
- exact MPN
- package
- page
- normalized bounding box
- region type
- crop URI
- crop hash
- verification method
- verification policy version
- verification outcome
- score
- score semantics
- retrieval/model identity

That gives us a chain.

**Result → Crop → Bounding box → Page → Exact datasheet bytes**

Now an AI doesn't just know *what* was retrieved.

We can know **where it came from, which exact document produced it, how it was verified and what the score is actually allowed to mean.**

That last part became surprisingly important.

---

## A similarity score is not a probability

Our deterministic baseline can emit a score with semantics like:

heuristic_evidence_strength

It cannot silently call that:

calibrated_probability

Because those are different claims.

"This strongly resembles the requested evidence" is not equivalent to "there is a 97% probability this evidence is correct."

Only a separately calibrated visual verification policy should be allowed to expose probability-like semantics.

It sounds like a tiny API design decision.

But when probabilistic models become part of an engineering pipeline, **the meaning of confidence becomes part of the safety boundary.**

---

## Then we realized the caller could be wrong too

Suppose someone sends DS-ViRe:

```
Manufacturer: Texas Instruments
MPN: TPS5430DDAR
Package: SO-PowerPAD-8

```

The easiest implementation would be to trust that.

But the caller saying:

> This is a TPS5430DDAR datasheet.

doesn't make the PDF a TPS5430DDAR datasheet.

So DS-ViRe treats caller-provided identity as a **hypothesis**.

The document has to independently ground:

- manufacturer
- exact token-bounded MPN
- package association

And "they all appear somewhere in the PDF" isn't enough either.

Datasheets often describe entire device families with multiple orderable variants.

For example:

**TPS5430DDAR** Package: SO-PowerPAD-8

**TPS5430DDAG4** Package: SO-PowerPAD-8

**TPS5430DR** Package: SO-8

**TPS5430DG4** Package: SO-8

A package string appearing somewhere else in the document isn't evidence that it belongs to the requested MPN.

So the identity boundary became stricter:

**Caller input is a claim. The datasheet has to provide the evidence.**

---

## The architecture

The current DS-ViRe architecture can roughly be separated into two paths.

The first is the heavier document-processing path.

We ingest the document, enforce the PDF boundary, ground identity, render pages, propose regions and build the retrieval representation.

The second is the query path.

Here we want the expensive work bounded as much as possible.

Instead of running the most expensive visual comparison against everything, we narrow the candidate set first.

The retrieval core combines ideas including:

- lexical/BM25 retrieval
- dense retrieval
- reciprocal rank fusion
- bounded late-interaction MaxSim
- typed intent
- region-level candidates
- verification

![Architecture: a heavy offline path (ingest, render pages, propose regions, build text and visual indexes, content-addressed evidence packs) feeding an interactive query path (typed intent and lexical gate, hybrid candidate retrieval, bounded top-K MaxSim, evidence verification, evidence result).](/posts/ds-vire/2.jpg)

One of the principles behind DS-ViRe is:

**Don't use the most expensive model where a cheaper signal can eliminate the candidate first.**

And semiconductor datasheets have a lot of cheap, incredibly useful signals.

We learned that the hard way from the benchmark.

---

## The boring baseline absolutely destroyed the vision models

Going into this, I expected the visual models to dominate.

They didn't.

Our current development benchmark contains:

**Development benchmark**

Documents: **30** Candidate regions: **209** Queries: **90** Ranked query-candidate pairs: **18,810** Query intents: **pinout, package, table**

We evaluated every system against the same candidate universe.

And got this:

**Lexical + layout**

nDCG@5: **0.963** Recall@5: **1.000** MAP: **0.950**

**ColSmol-256M**

nDCG@5: **0.417** Recall@5: **0.544** MAP: **0.395**

**OpenCLIP**

nDCG@5: **0.100** Recall@5: **0.122** MAP: **0.120**

Yep.

The boring lexical + layout baseline demolished the generic visual models.

And that result actually made DS-ViRe better.

---

### Datasheets contain ridiculously strong text signals

Think about strings like:

TPS5430

LQFP100

BOOT

VIN

Pin Functions

Package Information

These aren't vague semantic concepts.

They're extremely precise identifiers.

If someone asks for a TPS5430 pinout, throwing away TPS5430 because "vision is cooler" makes no sense.

The lesson wasn't:

**Visual retrieval is useless.**

The lesson was:

**Don't force one modality to solve a multimodal engineering problem.**

Text matters.

Layout matters.

Visual semantics matter.

Part identity matters.

The architecture should combine them.

That's why DS-ViRe became hybrid instead of becoming another "put a VLM on everything" project.

---

## The visual model tells another interesting story

ColSmol-256M currently reaches:

**Overall development results**

nDCG@5: **0.417** Recall@5: **0.544** MAP: **0.395**

But breaking that down by intent is much more interesting.

**Package retrieval**

nDCG@5: **0.583** Recall@5: **0.633**

**Pinout retrieval**

nDCG@5: **0.427** Recall@5: **0.667**

**Table retrieval**

nDCG@5: **0.241** Recall@5: **0.333**

Tables are painful.

Which honestly makes sense.

A semiconductor table is simultaneously:

**visual + textual + spatial + structured**

It's almost the perfect example of why this problem doesn't fit neatly into one representation.

And I want to be very clear about these numbers:

**These are development results, not production accuracy claims.**

The current development query set is deterministic/template-based and isn't the independently human-reviewed benchmark we're ultimately aiming for.

The repository records those limitations alongside the results.

Because benchmark numbers without their limitations are just marketing.

---

## We failed our own gate

This is probably my favorite part of the project.

Eventually, if DS-ViRe evidence is going to influence generated engineering artifacts, we need a point where the system can say:

> This is trustworthy enough to continue.

It's very easy to build the system first, evaluate it and then choose whatever threshold makes the results look successful.

So we froze the threshold first.

In a previous held-out cycle, the positive coverage requirement was:

**50%**

The result:

**46.7%**

Wrong figures or identities accepted:

**0**

So the system was conservative, but it still failed the coverage requirement.

There were two possible responses.

Change the requirement to 45%.

Or admit we failed.

We failed.

**Automated catalog publication stayed disabled.**

46.7 is less than 50.

No amount of AI enthusiasm changes basic arithmetic.

And weirdly, I'm happier publishing that number than I would be quietly moving the goalpost.

---

## So the next evaluation is preregistered

For the next retrieval cycle, we wanted to make it much harder for ourselves to accidentally tune the benchmark around the model.

So the evaluation plan is sealed before:

- source download
- content hashing
- page rendering
- region annotation
- query authoring
- model scoring

Calibration and evaluation use separate document families.

The selected families cover multiple categories across Texas Instruments and NXP, including sensors, motor drivers, ADCs, RTCs, CAN devices and power components.

Queries have rules too.

They must be:

- manually written
- natural language
- written before model scoring
- independently reviewed
- not template-only
- not model-generated
- not edited after seeing the scores

Then the evaluation system gets one shot.

Run it.

Publish pass or fail.

Don't retune using the evaluation results and pretend they're still held out.

![Preregistered evaluation: preregister sources, splits, metrics and thresholds; acquire and hash sources; annotate regions without scores; independent human review; author queries before scoring; calibrate; run held-out evaluation once; a frozen gate either enables eligible automation or publishes the failure.](/posts/ds-vire/3.jpg)

---

## The gate isn't exactly friendly either

The frozen Cycle v4 gates include:

**Evaluation queries** Minimum: **36**

**Coverage** Required: **100%**

**Crop Recall@5 vs full-page retrieval** Minimum delta: **-0.01**

**Crop Recall@5 vs OpenCLIP** Minimum delta: **+0.15**

**Crop Recall@5 vs text RAG** Minimum delta: **+0.15**

**Verified wrong-figure rate** Maximum: **2%**

**Target GPU hot-query p95** Maximum: **800 ms**

**Indexing throughput** Minimum: **2 pages/second/GPU**

**Compressed crop pack vs full-page representation** Maximum ratio: **15%**

And every condition has to pass.

Not most of them.

All of them.

If it fails again, it fails again.

That's useful information too.

---

## What about performance?

On the current ColSmol development run, the target GPU was hilariously modest:

**NVIDIA GTX 1650, 4 GB**

**GPU hot-query performance**

Mean: **~179 ms** p95: **~254 ms** Target SLO: **800 ms**

So the current bounded MaxSim path comfortably passes the target hot-query SLO on that machine.

We also reproduced the query independently on CPU.

**Independent CPU reproduction**

Mean: **~838 ms** p95: **~1467 ms**

Obviously slower.

But this was the interesting part:

**Complete ranking order matched.**

Across **2,880 compared scores**:

Changed scores: **0**

Maximum absolute difference: **0.0**

Performance changed.

The ranking didn't.

That's the kind of boring result I love.

---

## The PDF itself is also an attack surface

Another thing that becomes obvious once you stop treating this as a demo:

Users upload PDFs.

PDFs are complicated binary documents.

Therefore the thing you're parsing is untrusted input.

So DS-ViRe's hosted boundary now includes things like:

- authentication before buffering PDF bodies
- request size limits
- bounded processing admission
- disposable parser/render workers
- wall-clock termination
- CPU and memory limits
- output limits
- scratch-space cleanup
- content-addressed caching
- atomic pack publication

Structurally repaired PDFs are also rejected instead of silently trusting reconstructed document relationships as engineering evidence.

The parser isn't authority either.

Neither is the retrieval model.

Neither is the LLM.

They all produce information that has to cross another boundary.

That principle eventually became really important when connecting DS-ViRe back to Tokito.

---

## DS-ViRe does not generate the symbol

This distinction matters.

DS-ViRe owns retrieval and evidence.

It does **not** own symbol geometry.

The downstream Tokito pipeline is deliberately separated.

![Symbol pipeline: DS-ViRe retrieval and provenance, EvidenceBundle, constrained model extraction, SymbolSpec, reconciliation, deterministic Tokito compiler, .tokito_sym, validation and publication policy, Tokito catalog.](/posts/ds-vire/4.jpg)

Conceptually:

**DS-ViRe → EvidenceBundle → Extraction → SymbolSpec → Reconciliation → Deterministic compiler → **.tokito_sym

The model is allowed to interpret evidence.

For example:

- pin names
- electrical semantics
- functional grouping
- aliases
- confidence
- evidence relationships

But the model does not get to freestyle the final symbol file.

It doesn't emit arbitrary coordinates.

It doesn't write catalog records.

It doesn't decide publication.

It doesn't generate random geometry and hope it looks nice.

The rule became:

> **Models interpret datasheet evidence. Deterministic code constructs symbols.**

---

## Why deterministic compilation?

Imagine asking an LLM to generate the entire symbol geometry.

Run 1:

```
VIN on the left
GND at the bottom
EN on the left

```

Run 2:

```
VIN at the top
GND on the left
EN somewhere else

```

Both might be "valid."

That's not what we want from an EDA artifact.

So Tokito's downstream compiler owns layout.

The same normalized SymbolSpec, layout-policy version and compiler version should produce the same canonical output and the same content hash.

Rules can encode things such as:

- positive supply pins toward the top
- ground/negative supply toward the bottom
- inputs and configuration pins on the left
- outputs on the right
- buses and GPIOs grouped consistently
- stable pin ordering
- electrical-grid spacing
- canonical properties and metadata

AI handles ambiguity.

Code handles invariants.

---

## Every generated pin should be traceable

This is the part that ties everything together.

Imagine a generated symbol contains:

```
Pin 1: BOOT

```

We should be able to walk backwards:

**BOOT → SymbolSpec pin → Evidence region IDs → Pinout/table crop → Bounding box → Page → Exact datasheet SHA-256**

![Provenance chain for one pin: generated pin BOOT / pin 1, SymbolSpec pin with evidence_region_ids, pinout or table EvidenceRegion, page and normalized bounding box, crop hash and datasheet SHA-256, exact source datasheet bytes.](/posts/ds-vire/5.jpg)

So a generated artifact isn't just:

> The AI said so.

It has a provenance chain.

If something looks suspicious later, you can trace it back to the exact evidence that influenced it.

That matters a lot more to me than making the model sound intelligent.

---

## The system also knows how to say no

One pattern kept appearing while we built this.

The easiest AI system to demo is one that always answers.

The safer engineering system is often one that knows when to stop.

DS-ViRe has typed failure boundaries for things like:

- unknown identity
- ambiguous variants
- malformed PDFs
- unsupported evidence
- conflicting pin information
- insufficient verification
- failed publication gates

Downstream extraction can abstain.

Reconciliation can reject conflicts.

The compiler can reject an invalid specification.

Publication can stay disabled.

That's intentional.

A useful engineering AI shouldn't be measured only by how often it answers.

Sometimes the most important behavior is refusing to invent one.

---

## From 5 hours to a very deep rabbit hole

The hackathon version of DS-ViRe was obviously nowhere near all of this.

It was a prototype built under ridiculous time constraints because we needed a way to get useful datasheet information into the Tokito workflow.

Then every time we tried to make one part more reliable, another question appeared.

How do we know this is the right figure?

How do we know this is the right variant?

What does this score mean?

Can the caller lie?

What happens with malformed PDFs?

Can evaluation leak into tuning?

Can an LLM directly publish a symbol?

Can we reproduce the ranking?

Can we trace every generated pin back to the source?

At some point, "visual RAG for datasheets" stopped being a useful description.

DS-ViRe had become a much broader question:

**How do you let probabilistic AI participate in an engineering workflow without quietly turning probabilities into authority?**

Our answer, at least for now, is to put evidence, provenance, deterministic boundaries and explicit abstention between the model and the artifact.

---

## Where DS-ViRe is today

The current release includes the foundations for:

- strict PDF admission and rendering
- manufacturer, MPN and package grounding
- figure/table proposals
- typed evidence contracts
- provenance and crop hashing
- authenticated service boundaries
- content-addressed evidence packs
- lexical, dense and late-interaction retrieval
- ColSmol integration
- reproducible development benchmarks
- release and dependency verification
- Tokito evidence-to-symbol contracts

But there are still things we deliberately haven't enabled.

Most importantly:

**Automated generated-symbol publication remains disabled.**

The previous held-out gate failed.

The next independently reviewed evaluation cycle still needs to pass.

The representative corpus needs to grow.

Visual verification needs proper calibration.

Longer workload evidence is still needed.

There is still a lot of work.

And that's fine.

I'd rather have a system that tells us exactly what isn't ready than a README claiming "production-ready AI" because the demo looked cool.

---

## Why open source DS-ViRe?

DS-ViRe is now open source.

Part of the reason is simple.

If we're going to make claims about retrieval, provenance, evaluation methodology and engineering evidence, people should be able to inspect how those claims are produced.

The repository includes the architecture docs, evidence contracts, evaluation protocol, benchmark artifacts, preregistration, reproduction workflow and the failure cases alongside the implementation.

Vendor datasheet PDFs themselves aren't redistributed.

Instead, source identity, hashes, geometry, judgments and result artifacts are kept reproducible without casually republishing copyrighted datasheet corpora.

There are easier ways to build a flashy demo.

This is probably not one of them.

But that's also what makes it fun.

---

## What comes next?

The immediate work is mostly unglamorous.

Which usually means it's the important stuff.

More independent human-authored evaluation queries.

More manufacturers.

More device families.

Harder negative examples.

Better table retrieval.

Calibrated visual verification.

Larger workload testing.

More adversarial PDFs.

And eventually, if the frozen gates actually pass, carefully enabling more of the downstream automation.

No threshold moving.

No "the model seemed confident."

No hiding the failed runs.

Just iterate, measure, break things, fix them and run the next frozen evaluation.

---

## The bigger idea

DS-ViRe started because we wanted an AI system to find a pinout.

The deeper we went, the less the interesting problem became "how do we retrieve an image?"

The interesting problem became trust.

AI is very good at operating in ambiguity.

Engineering systems are very good at enforcing invariants.

Trying to make one replace the other feels backwards.

So we're building around the boundary between them.

**Models interpret.**

**Retrieval finds evidence.**

**Verification decides what can move forward.**

**Deterministic code constructs the artifact.**

**Provenance lets us walk all the way back to the source.**

And when the evidence isn't good enough:

**stop.**

That is DS-ViRe today.

Still early.

Still failing some of our own gates.

But finally at the point where it feels less like a hackathon experiment and more like an engineering system worth seriously exploring.

If you're working on visual document retrieval, EDA, multimodal RAG, document intelligence, information retrieval, or just enjoy making AI systems prove where they got their answers from, I'd love to hear what you think.

DS-ViRe is open source under the TokitoAI organization on GitHub.

More experiments coming soon.

REPO: [https://github.com/TokitoAI/tokito-dsvire/](https://github.com/TokitoAI/tokito-dsvire/)

---

*Originally published on [LinkedIn](https://www.linkedin.com/pulse/ds-vire-what-ai-could-actually-read-datasheet-like-engineer-k-salal-exu1c) on 13 August 2026.*
