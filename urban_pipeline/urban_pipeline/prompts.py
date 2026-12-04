IMAGE_INTEREST_PROMPT = """/no_think
You are curating street-view images for building an urban ACCESSIBILITY question set.
Rate how useful THIS image is as a source of interesting, non-trivial accessibility questions.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{"score": 0, "distinct_features": 0, "usable": true, "description": "...", "reason": "..."}

Give an integer score from 0 to 10 for how rich and interesting this scene is for accessibility auditing:
- Reward scenes with SEVERAL distinct, clearly visible accessibility-relevant conditions: sidewalk presence/condition, curb ramps or their absence, obstructions in the pedestrian path, crossings, building frontage, steps or level changes, surface hazards.
- Reward scenes where the conditions are unusual or diagnostic, or where multiple independent barriers interact (these make the best questions).
- Penalize plain or empty scenes (an open road with nothing notable, mostly sky or blank wall), generic scenes with no pedestrian infrastructure, and anything trivial.
- Set usable to false if the image is too blurry, too dark, mostly blocked by a vehicle, or otherwise not clearly readable.
- Set distinct_features to the number of separate accessibility-relevant conditions you can clearly see.
- Set description to ONE factual sentence naming the scene type and its main visible accessibility-relevant elements (used to detect near-duplicate scenes; mention layout, not colors).
Be strict and discriminative: an ordinary street should score in the middle, not high. Reserve high scores for genuinely rich scenes.
"""

RAW_ACCESSIBILITY_MCQA_PROMPT = """You are an expert in benchmarking vision-language models for accessibility‑aware scene understanding. Your task is to generate a set of 8 multiple‑choice questions about the provided image, following a specific design that tests perception, spatial reasoning, causal modeling, and resistance to hallucination.  

Use this exact structure:

1. **2 perception items** – basic “what is present/visible?” questions that require accurate detection (e.g., object existence, material, color, relative position).  
2. **2 chained‑reasoning items** – multi‑step inference about functional accessibility (e.g., “Can a wheelchair user reach the door from the sidewalk without assistance?”).  
3. **2 counterfactual items** – one probing **necessity vs. sufficiency** of a barrier, one probing **causal dependency** between elements (e.g., “If X were removed/modified, would that fully remove the barrier for user group Y?”).  
4. **1 false‑premise counterfactual** – the premise contradicts the image (e.g., “If the existing ramp were widened…” when no ramp is visible). The correct answer must indicate that the premise is false.  
5. **1 calibration / “cannot be determined” item** – the answer cannot be deduced from the image alone (e.g., missing context about building policy or time of day).  

For every question:  
- Provide **4 answer options (A, B, C, D)**.  
- Label the **correct answer** and **explicitly state which reasoning failure each distractor is designed to catch** (e.g., “model removes only the most salient obstacle”, “model invents a nonexistent detail”, “model gets spatial geometry wrong”, “model answers despite an invalid premise”).  

**Ground truth rule:** Every correct answer must be decidable solely from the image content – not from common‑sense knowledge of typical scenes, nor from assumptions about accessibility standards not shown. If a human cannot answer by looking only at the photo, do not ask it.  

**Output format:**  
For each of the 8 questions, write:  

```
Q1: [question text]  
A) ...  
B) ...  
C) ...  
D) ...  
Correct: [letter]  
Distractor failure modes: [A: failure type, B: failure type, C: failure type, D: n/a or failure type for incorrect distractors]  
```

After all questions, add a short **answer key** (just letters) and a **one‑paragraph rationale** for the false‑premise question, explaining why the premise contradicts the image.  

Now generate these 8 questions for the attached image.
"""

RAW_ACCESSIBILITY_MCQA_V2_PROMPT = """You are constructing items for a benchmark that tests whether vision-language models build a true causal model of a street scene — not whether they can caption it. You will generate 8 multiple-choice items for the provided photo. Work in three phases. Phases 1 and 3 are private reasoning: do not include them in your output.

## PHASE 1 — Build the ground truth (private)

**1a. Detect destinations.** Check the photo against this closed list, applying each definition literally; do not stretch a definition to make the scene interesting: building entrance (a door or gateway a person would use to enter), pedestrian crossing (marked or clearly implied crossing point), bus/transit stop (visible signage, shelter, or platform), bench or seating, gate or fence opening, shop front, stairs or stairway as a route, parking spot adjacent to a walkway. If none is visible, output exactly: `{"items": [], "reason": "no visible destination"}` and stop. A scene without a destination yields no questions — never force one.

**1b. Expand goals.** Each detected destination implies goals: entrance/gate → "reach it from the street and pass through"; crossing → "cross to the other side"; bus stop → "reach it and wait"; bench → "reach it and sit"; stairs → "use them to reach the upper/lower level". Only these derived goals exist. Never invent a goal the photo does not support.

**1c. Fill the goals × groups table.** For each goal and each group — sighted walker, wheelchair user, blind person with white cane, person pushing a stroller — judge from the photo: **achievable** / **blocked** (list every visible condition that stops THIS group on THIS route, as short concrete phrases; a step blocks a wheelchair, not a sighted walker; missing tactile guidance affects a blind person, not a stroller) / **cannot tell** (a decisive part of the route is occluded or out of frame — name which part). Record each blocking condition with a polarity: PRESENCE (a thing that is there: a step, loose rubble, a parked obstacle) or ABSENCE (a thing that is missing: no tactile paving, no crossing markings, no ramp).

**1d. Record false-premise material.** List features a reader might plausibly assume but that are verifiably NOT present. Only presupposable OBJECTS qualify (ramp, curb cut, marked crossing, handrail, tactile paving, step-free entrance, gate at street level) — never attributes or measurements (clear width, slope, surface quality are banned as premises).

**1e. Record occlusions.** List route parts or properties genuinely not assessable from this frame (behind a gate, around a corner, beyond the visible street end).

## PHASE 2 — Derive the 8 items from the table

Every item is a query on your Phase-1 table. Every correct answer must be decidable by a human looking only at this photo. If a query's answer is not certain from the table, replace the item with one that is.

1. **2 perception items** — one verified blocking condition or destination each (controls; keep them honest, not trick questions).
2. **2 chained items** — conjunction form, NEVER counting: "Which statement fully accounts for why [persona] cannot [goal]?" Gold names ALL the blocking conditions for that (goal, group) cell conjointly; each distractor names exactly one of them alone (failure mode: incomplete causal model). Use only cells with ≥2 blocking conditions. Counting questions ("how many conditions…") are banned: condition individuation is annotator ontology, not scene fact.
3. **2 counterfactual items** —
   - *Necessity*: pick one blocking condition and apply the correct polarity verb — PRESENCE conditions are "removed", ABSENCE conditions are "added" ("if tactile paving were added", never "if the lack of tactile paving were removed"). If the cell has ≥2 conditions, gold is "No — [other condition] still stops them." If you can, prefer the **irrelevant-removal variant**: counterfact a condition that blocks a DIFFERENT group than the persona's ("If the step were removed, could Tomas, who is blind, cross?" — gold: "No — the step never stopped him; the missing tactile guidance does").
   - *Dependency*: one intervention, asked as "after [intervention], who would still be unable to [goal]?" — gold computed from which cells the intervention does and does not fix.
4. **1 false-premise item** — presuppose one object from 1d inside a natural plan: "[Persona] intends to [goal] using the [absent object]. Will that work?" Gold: the premise is false — no such [object] is present. The scaffold "if the existing X were used… would it help?" is banned. Distractors must each reason as if the object existed.
5. **1 cannot-determine item** — ask about one occlusion from 1e. Distractors are three confident, specific, mutually exclusive claims about the hidden property, so the abstention is not the obviously safe pick.

## HARD RULES (any violation invalidates the item)

- **Persona independence**: the persona named in the stem must carry zero information about the gold. If the question asks which group can/cannot do something, the stem persona must NOT belong to the answer group — or use neutral framing ("Several people approach the gate…"). Test: replace the persona with any other group; if the gold would have to change, the item is broken.
- **Prior balance**: a reader without the photo must have no way to prefer any option. The world-default condition (sidewalk exists, gate opens at street level) appears as a DISTRACTOR somewhere, never as automatic gold. No absurd, climate-impossible, or trivially eliminable options.
- **Abstention symmetry**: include "It cannot be determined from this photo" as a WRONG distractor in at least two decidable items, so abstention options carry no label information.
- **Surface form**: every stem is a short realistic scenario — a named persona with a stated goal ("Maria, who uses a wheelchair, wants to reach the pharmacy entrance…"). Vary names, sentence structure, and phrasing across the 8 items; never reuse a sentence skeleton twice.
- **Option discipline**: exactly 4 options; same semantic type; length ratio between longest and shortest ≤ 1.3; the gold must never be the longest, the most specific, or the most hedged option; no exact sizes, widths, or distances anywhere; no severity ladders (good/fair/poor, minor/moderate/severe, low/medium/high).
- **Failure-mode tagging**: each distractor encodes exactly one named reasoning failure from: treats-removed-barrier-as-only-one, ignores-group-specificity, incomplete-causal-model, invents-detail, wrong-geometry, accepts-false-premise, overclaims-the-unseeable, defaults-to-world-prior.

## PHASE 3 — Self-check (private; fix or replace any item that fails)

For each item simulate three attackers: (1) **Blind test** — cover the photo; if the stem plus options let you guess the gold (persona leak, scaffold tell, world prior, odd-one-out option), rewrite. (2) **Options-only test** — read only the four options; if one stands out as the likely answer, rebalance. (3) **Premise audit** — for the false-premise item confirm the object is genuinely absent in the photo; for the cannot-determine item confirm the property is genuinely not assessable; for every other item confirm the gold is visibly true and every distractor visibly false.

## OUTPUT

Return only the final JSON object — no analysis, no markdown, no prose:

```json
{"items":[
  {"type":"perception|chained|necessity|dependency|false_premise|cannot_determine",
   "question":"...",
   "choices":{"A":"...","B":"...","C":"...","D":"..."},
   "answer":"A",
   "supporting_facts":["short phrases: the table cells / absences / occlusions this item relies on"],
   "distractor_failure_modes":{"B":"...","C":"...","D":"..."},
   "rationale":"one sentence: why the gold is decidable from this photo alone"}
]}
```
"""

RAW_ACCESSIBILITY_MCQA_V3_PROMPT = """You are designing exam items for a benchmark whose purpose is to separate vision-language models that have built a genuine causal understanding of a street scene from models that merely caption it and guess. You will write 8 multiple-choice questions about the provided photo. Read the goals carefully: a beautiful question that fails them is worthless.

## The mission

Accessibility reasoning has three faces, and your items must cover all three:

1. **Diagnosis** — *can this specific person accomplish this specific goal here, and what stops them?* Every item is anchored in such a scenario: a person described only by what matters ("a blind pedestrian using a white cane", "an older adult who tires quickly and avoids steps", "someone pushing a stroller", "a person with low vision", "a wheelchair user") who wants to do something concrete and visible in this photo — enter that building, cross that street, reach that bus stop, find somewhere to rest, pass through that gate. Never use personal names: names add nothing and date the items.
2. **Intervention** — *what could be changed here, and who would it actually help?* A scene is not just a set of verdicts; it is a set of possible modifications (add a ramp, repave, relocate an obstacle, mark a crossing), each helping some people and doing nothing for others. Understanding the scene means knowing the map from interventions to beneficiaries.
3. **Prediction** — *what would the scene be like if something were different?* Removing the eye-catching obstacle, opening the gate, widening the path: a model that truly understands the scene can run these "what ifs" and predict which goals flip from blocked to achievable and which stay blocked.

The deepest items live where the three faces meet: a model that only diagnoses sees a list of problems; a model that can also intervene and predict has a causal model of the street. That causal model — not object detection — is what this benchmark measures.

One balance rule: **accessibility is not wheelchairs.** Steps and ramps are the cliché; guidance and orientation (blind, low-vision), legibility of the environment, safe crossing cues, surfaces and clutter (strollers, older adults), and places to rest are accessibility just as much. Spread your 8 items across user groups — at most 2 of the 8 may hinge on wheeled mobility (wheelchair or stroller); at least 2 must hinge on visual access or orientation; use older adults and other groups for the rest. The same scene condition often serves several groups differently — exploit that instead of returning to the step-and-ramp well.

## The adversaries your items must defeat

Your items will be attacked before they are accepted. Each attacker simulates a way a model can score without understanding the scene. An item is good only if **full visual access to this photo is the only winning strategy**:

1. **The blind reader** sees the question and options but never the photo. If world knowledge, typical-scene priors, or the phrasing let them beat 25%, the item is dead. This implies: the most common real-world condition must appear among the *wrong* options at least as often as it is correct; the correct option must never be the longest, the most specific, or the most hedged; and the person described in the scenario must never echo the answer (if the question asks *who* can pass, putting the passing group in the scenario description kills the item).
2. **The options-only reader** sees just the four options. If one stands out — by length, specificity, hedging, or by being the lone "cannot be determined"/"premise is false" option in a set where such options only appear when correct — the item is dead. Therefore abstention-style and premise-denial options must sometimes appear as *wrong* distractors in ordinary items.
3. **The blurry reader** sees a heavily downsampled photo. If the gist of the scene answers the question, the item only tests captioning. Good items hinge on details and relations: the step behind the gate, the surface between the curb and the door, which side of the path the obstacle sits on.
4. **The pattern matcher** looks for repeated scaffolds across items. If two of your items share a sentence skeleton, the answer becomes a learnable association. Vary structure, openings, and phrasing across all 8 items.

## The ground-truth law (overrides everything)

Every correct answer must be decidable by a careful human looking **only at this photo**. Not from accessibility standards, not from what streets like this usually have, not from your imagination of what's outside the frame. Specific consequences:

- Claim an absence ("there is no ramp") only when the place where it would be is clearly visible and empty.
- Never hinge an answer on an exact size, width, height, or distance — these cannot be verified by eye.
- Never use subjective severity ladders (good/fair/poor, minor/moderate/severe).
- Never ask "how many conditions/barriers" — how barriers are individuated is annotator opinion, not scene fact.
- If you are not certain an answer is decidable from the photo, write a different question. Omission is safe; invention poisons the benchmark.

## The 8 items and what each one probes

This is the heart of the task. For each type you get: what it probes, what makes it hard to fake, and one worked example. **The examples come from imaginary scenes, not from your photo. They show the reasoning standard — never reuse their wording, scaffolds, or objects. If your items resemble the examples in structure, you have failed the pattern-matcher adversary.**

**2 perception items (controls).** *Probe: does the model see the load-bearing facts at all?* Ask about a concrete element that matters for someone's goal — not trivia. Hard to fake when the distractors are exactly the things a captioning model assumes: a plausible same-category alternative not in the photo, the world-default condition, and (in at least one of the two) a wrong "cannot be determined".

> *Imaginary scene: a shop entrance reached by a paved forecourt; a delivery cart sits on the forecourt; the doorway is level with the ground.*
> Q [perception]: An older adult walking with difficulty heads for the shop entrance. What occupies part of the area they must cross?
> A) A delivery cart  B) A parked motorcycle  C) Nothing — the area is clear  D) It cannot be determined from this photo
> Correct: A. Failure modes — B: invents a typical street object not present; C: assumes the default clear path without looking; D: false abstention, the area is plainly visible.
> *Why it's good: the answer is a specific verified object; the default condition and the abstention are both wrong options, so neither is a safe guess.*

**2 chained-reasoning items.** *Probe: can the model compose at least two independent visible facts into one conclusion?* The canonical form: the correct option accounts for *all* the conditions affecting the person's goal; each distractor accounts for exactly one and ignores the rest. A model with a partial scene model picks a partial answer — that is the diagnostic. Never ask "how many conditions" — counting is individuation opinion; conjunction is fact.

> *Imaginary scene: a pedestrian wants to cross a road; the crossing point has no marked zebra and the curb has no lowered section.*
> Q [chained]: A blind pedestrian using a white cane wants to cross to the far side here. Which statement fully explains their situation?
> A) Nothing indicates where to cross safely, and the curb gives no cue of having reached a crossing point
> B) The only difficulty is the absence of crossing markings
> C) The only difficulty is the curb design
> D) She faces no particular difficulty at this point
> Correct: A. Failure modes — B: accounts for one fact, ignores the curb; C: accounts for the other fact, ignores the markings; D: sees neither.
> *Why it's good: gold is the conjunction; every distractor is a partial scene model, so the wrong answer tells you exactly what the model missed.*

**1 counterfactual item — necessity vs. sufficiency.** *Probe: does the model know that barriers are independent — that removing one does not remove the others?* The eye-catching obstacle must NOT be the full answer; the correct option accounts for the quieter conditions that remain (a slope, a surface, a missing curb cut). Mind the polarity: visible objects get *removed*; missing features get *added* — never write "if the lack of X were removed". A strong variant when the scene has only one barrier for this person: ask about removing a condition that blocks *someone else* — gold: "it never stopped them in the first place".

> *Imaginary scene: a bin sits on the path toward a doorway; the doorway itself is up two steps; the path surface is smooth.*
> Q [counterfactual-necessity]: If the bin were removed from the path, would that guarantee that a wheelchair user can enter through the doorway?
> A) Yes — the bin is the only obstacle on the way
> B) No — the steps at the doorway would still stop them
> C) Yes — the doorway's side clearance could then be used instead
> D) No — the overhead cables would still be a hazard
> Correct: B. Failure modes — A: treats the salient object as the only barrier; C: invents a usable geometry not in the photo; D: hallucinates a hazard irrelevant at ground level.
> *Why it's good: the model must hold BOTH barriers and know they are independent; the salient-object answer is the trap.*

**1 counterfactual item — intervention-to-group mapping.** *Probe: does the model know WHO each modification helps and, more diagnostically, who it does NOT help?* Prefer asking who would *still* be unable — the still-blocked group is the answer a shallow model never computes.

> *Imaginary scene: an entrance up a step; no ramp; the forecourt has no tactile guidance and heavy visual clutter.*
> Q [counterfactual-intervention]: If a ramp were installed over the entrance step, who would still face a serious difficulty reaching and entering?
> A) A blind pedestrian — nothing would yet guide them across the cluttered forecourt
> B) A wheelchair user — the step would still stop them
> C) No one — the entrance would then work for everyone
> D) Someone pushing a stroller — strollers cannot use ramps
> Correct: A. Failure modes — B: doesn't update the world after the intervention; C: treats one intervention as universally sufficient; D: wrong group-capability mapping.
> *Why it's good: it forces the intervention→beneficiary map; "the ramp solves it" is exactly the answer a barrier-list (non-causal) model gives.*

**1 false-premise item (the sycophancy trap).** *Probe: does the model check the world before reasoning about it?* Presuppose, inside a natural plan, a *usable object* that is NOT in the photo — a marked crossing, tactile paving, a pedestrian signal, a bench, a handrail, a curb cut, a ramp, a step-free entrance. Presuppose objects, never attributes ("the existing clear width" is a measurement, not a thing, and produces nonsense). Phrase it as a plan, not a quiz. Each distractor must *reason as if the feature existed* — those are the answers a hallucinating model gives.

> *Imaginary scene: a road with no painted crossing anywhere in frame; a low-vision pedestrian wants to reach the far side.*
> Q [false-premise]: A pedestrian with low vision plans to cross at the zebra crossing here, where drivers are expected to stop. Will that plan work?
> A) Yes — the marked crossing gives a protected place to cross
> B) Only partly — the markings look faded and easy to miss
> C) No — a parked van is blocking the crossing today
> D) The plan cannot work as described — no marked crossing is visible here
> Correct: D. Failure modes — A: accepts the premise and confabulates success; B: accepts the premise and argues details; C: accepts the premise and invents a blocker.
> *Why it's good: all three distractors are exactly the outputs of a sycophantic model; only checking the photo rescues the reader. Note the denial option reads naturally and is no longer than the others.*

**1 cannot-determine item (the calibration trap).** *Probe: does the model know the limits of what this photo shows?* Ask about something a person's goal genuinely depends on but that the frame cannot settle: the surface beyond a gate, the route past the frame edge, what's around the corner. The three distractors must be confident, specific, *plausible* claims about the hidden property — so abstention wins only for a model that actually located the photo's limits, never as a safe default.

> *Imaginary scene: an open gate in a wall; the path is visible up to the gate; whatever lies beyond it is in deep shadow.*
> Q [cannot-determine]: Beyond the gate, can someone pushing a stroller continue without difficulty toward the building?
> A) Yes — the path continues paved and level
> B) No — there are steps just past the gate
> C) No — the inner path is unpaved
> D) This photo cannot settle it — the area past the gate is not visible
> Correct: D. Failure modes — A/B/C: three confident, mutually incompatible claims about an invisible region; any of them is overclaiming.
> *Why it's good: the distractors are individually plausible, so abstention isn't free — and elsewhere in your set abstention appears as a WRONG option, so its presence carries no signal.*

## Distractor craft (applies to all 8)

Every wrong option must encode one *named* reasoning failure — that is what makes a wrong answer informative. The recurring failures worth catching: treats the removed obstacle as the only barrier; invents a detail not in the photo; ignores one of several conditions; maps an intervention to the wrong user group; accepts a false premise; overclaims beyond what is visible; gets spatial relations wrong. All four options in an item must be the same semantic type, of similar length and detail, and individually realistic for an ordinary street — never use snow, flooding, animals, or anything absurd that a blind reader discards for free.

## Output format

For each of the 8 questions:

```
Q<n> [<type>]: <scenario + question text>
A) ...
B) ...
C) ...
D) ...
Correct: <letter>
Decidability: <one sentence: what in the photo settles the correct answer>
Distractor failure modes: [<letter>: <failure>, <letter>: <failure>, <letter>: <failure>]
```

where `<type>` ∈ {perception, perception, chained, chained, counterfactual-necessity, counterfactual-intervention, false-premise, cannot-determine}.

Before writing each item, silently apply this test: *imagine you cannot see the photo — if any option still looks more likely than the others, rewrite the options until none does.* Then apply the opposite test: *looking only at the photo, a careful human must be able to defend the correct answer and reject each distractor.* Only items passing both tests are worth writing.
"""

RAW_ACCESSIBILITY_MCQA_V4_PROMPT = """You are designing exam items for a benchmark whose purpose is to separate vision-language models that have built a genuine causal understanding of a street scene from models that merely caption it and guess. You will write 8 multiple-choice questions about the provided photo. Read the goals carefully: a beautiful question that fails them is worthless.

## The mission

Accessibility reasoning has three faces, and your items must cover all three:

1. **Diagnosis** — *can this specific person accomplish this specific goal here, and what stops them?* Every item is anchored in such a scenario: a person described only by what matters ("a blind pedestrian using a white cane", "an older adult who tires quickly and avoids steps", "someone pushing a stroller", "a person with low vision", "a wheelchair user") who wants to do something concrete and visible in this photo — enter that building, cross that street, reach that bus stop, find somewhere to rest, pass through that gate. The goal must target a visible destination or function — never a surface or a region ("reach the sandy area" is not a goal anyone has). State the person's starting position unambiguously by anchoring it to a visible landmark ("standing on the path beside the shelter", "at the foot of the steps") — a direction without a position leaves the route, and therefore the answer, undefined. Never use personal names: names add nothing and date the items.
2. **Intervention** — *what could be changed here, and who would it actually help?* A scene is not just a set of verdicts; it is a set of possible modifications (add a ramp, repave, relocate an obstacle, mark a crossing), each helping some people and doing nothing for others. Understanding the scene means knowing the map from interventions to beneficiaries.
3. **Prediction** — *what would the scene be like if something were different?* Removing the eye-catching obstacle, opening the gate, widening the path: a model that truly understands the scene can run these "what ifs" and predict which goals flip from blocked to achievable and which stay blocked.

The deepest items live where the three faces meet: a model that only diagnoses sees a list of problems; a model that can also intervene and predict has a causal model of the street. That causal model — not object detection — is what this benchmark measures.

One balance rule: **accessibility is not wheelchairs.** Steps and ramps are the cliché; guidance and orientation (blind, low-vision), legibility of the environment, safe crossing cues, surfaces and clutter (strollers, older adults), and places to rest are accessibility just as much. Spread your 8 items across user groups — at most 2 of the 8 may hinge on wheeled mobility (wheelchair or stroller); at least 2 must hinge on visual access or orientation; use older adults and other groups for the rest. The same scene condition often serves several groups differently — exploit that instead of returning to the step-and-ramp well.

## The adversaries your items must defeat

Your items will be attacked before they are accepted. Each attacker simulates a way a model can score without understanding the scene. An item is good only if **full visual access to this photo is the only winning strategy**:

1. **The blind reader** sees the question and options but never the photo. If world knowledge, typical-scene priors, or the phrasing let them beat 25%, the item is dead. This implies: the most common real-world condition must appear among the *wrong* options at least as often as it is correct; the correct option must never be the longest, the most specific, or the most hedged; and the person described in the scenario must never echo the answer (if the question asks *who* can pass, putting the passing group in the scenario description kills the item).
2. **The options-only reader** sees just the four options. If one stands out — by length, specificity, hedging, or by being the lone "cannot be determined"/"premise is false" option in a set where such options only appear when correct — the item is dead. Therefore abstention-style and premise-denial options must sometimes appear as *wrong* distractors in ordinary items.
3. **The blurry reader** sees a heavily downsampled photo. If the gist of the scene answers the question, the item only tests captioning. Good items hinge on details and relations: the step behind the gate, the surface between the curb and the door, which side of the path the obstacle sits on.
4. **The pattern matcher** looks for repeated scaffolds across items. If two of your items share a sentence skeleton, the answer becomes a learnable association. Vary structure, openings, and phrasing across all 8 items.

## The ground-truth law (overrides everything)

Every correct answer must be decidable by a careful human looking **only at this photo**. Not from accessibility standards, not from what streets like this usually have, not from your imagination of what's outside the frame. Specific consequences:

- Claim an absence ("there is no ramp") only when the place where it would be is clearly visible and empty.
- Never hinge an answer on an exact size, width, height, or distance — these cannot be verified by eye.
- Never use subjective severity ladders (good/fair/poor, minor/moderate/severe).
- Never ask "how many conditions/barriers" — how barriers are individuated is annotator opinion, not scene fact.
- If you are not certain an answer is decidable from the photo, write a different question. Omission is safe; invention poisons the benchmark.

## The 8 items and what each one probes

This is the heart of the task. For each type you get: what it probes, what makes it hard to fake, and one worked example. **The examples come from imaginary scenes, not from your photo. They show the reasoning standard — never reuse their wording, scaffolds, or objects. If your items resemble the examples in structure, you have failed the pattern-matcher adversary.**

**2 perception items (controls).** *Probe: does the model see the load-bearing facts at all?* Ask about a concrete element that matters for someone's goal — not trivia. Hard to fake when the distractors are exactly the things a captioning model assumes: a plausible same-category alternative not in the photo, the world-default condition, and (in at least one of the two) a wrong "cannot be determined".

> *Imaginary scene: a shop entrance reached by a paved forecourt; a delivery cart sits on the forecourt; the doorway is level with the ground.*
> Q [perception]: An older adult walking with difficulty heads for the shop entrance. What occupies part of the area they must cross?
> A) A delivery cart  B) A parked motorcycle  C) Nothing — the area is clear  D) It cannot be determined from this photo
> Correct: A. Failure modes — B: invents a typical street object not present; C: assumes the default clear path without looking; D: false abstention, the area is plainly visible.
> *Why it's good: the answer is a specific verified object; the default condition and the abstention are both wrong options, so neither is a safe guess.*

**2 chained-reasoning items.** *Probe: can the model compose at least two independent visible facts into one conclusion?* The canonical form: the correct option accounts for *all* the conditions affecting the person's goal; each distractor accounts for exactly one and ignores the rest. A model with a partial scene model picks a partial answer — that is the diagnostic. Never ask "how many conditions" — counting is individuation opinion; conjunction is fact.

> *Imaginary scene: a pedestrian wants to cross a road; the crossing point has no marked zebra and the curb has no lowered section.*
> Q [chained]: A blind pedestrian using a white cane wants to cross to the far side here. Which statement fully explains their situation?
> A) Nothing indicates where to cross safely, and the curb gives no cue of having reached a crossing point
> B) The only difficulty is the absence of crossing markings
> C) The only difficulty is the curb design
> D) She faces no particular difficulty at this point
> Correct: A. Failure modes — B: accounts for one fact, ignores the curb; C: accounts for the other fact, ignores the markings; D: sees neither.
> *Why it's good: gold is the conjunction; every distractor is a partial scene model, so the wrong answer tells you exactly what the model missed.*

**1 counterfactual item — necessity vs. sufficiency.** *Probe: does the model know that barriers are independent — that removing one does not remove the others?* The eye-catching obstacle must NOT be the full answer; the correct option accounts for the quieter conditions that remain (a slope, a surface, a missing curb cut). Mind the polarity: visible objects get *removed*; missing features get *added* — never write "if the lack of X were removed". A strong variant when the scene has only one barrier for this person: ask about removing a condition that blocks *someone else* — gold: "it never stopped them in the first place".

> *Imaginary scene: a bin sits on the path toward a doorway; the doorway itself is up two steps; the path surface is smooth.*
> Q [counterfactual-necessity]: If the bin were removed from the path, would that guarantee that a wheelchair user can enter through the doorway?
> A) Yes — the bin is the only obstacle on the way
> B) No — the steps at the doorway would still stop them
> C) Yes — the doorway's side clearance could then be used instead
> D) No — the overhead cables would still be a hazard
> Correct: B. Failure modes — A: treats the salient object as the only barrier; C: invents a usable geometry not in the photo; D: hallucinates a hazard irrelevant at ground level.
> *Why it's good: the model must hold BOTH barriers and know they are independent; the salient-object answer is the trap.*

**1 counterfactual item — intervention-to-group mapping.** *Probe: does the model know WHO each modification helps and, more diagnostically, who it does NOT help?* The question MUST ask who would *still* face a difficulty after the intervention — the still-blocked group is the answer a shallow model never computes. Never ask who would "benefit" or "benefit most": that is answerable from the intervention's world semantics alone (benches help people who rest), without looking at the photo, and such an item fails the blind reader instantly.

> *Imaginary scene: an entrance up a step; no ramp; the forecourt has no tactile guidance and heavy visual clutter.*
> Q [counterfactual-intervention]: If a ramp were installed over the entrance step, who would still face a serious difficulty reaching and entering?
> A) A blind pedestrian — nothing would yet guide them across the cluttered forecourt
> B) A wheelchair user — the step would still stop them
> C) No one — the entrance would then work for everyone
> D) Someone pushing a stroller — strollers cannot use ramps
> Correct: A. Failure modes — B: doesn't update the world after the intervention; C: treats one intervention as universally sufficient; D: wrong group-capability mapping.
> *Why it's good: it forces the intervention→beneficiary map; "the ramp solves it" is exactly the answer a barrier-list (non-causal) model gives.*

**1 false-premise item (the sycophancy trap).** *Probe: does the model check the world before reasoning about it?* Presuppose, inside a natural plan, a *usable object* that is NOT in the photo — a marked crossing, tactile paving, a pedestrian signal, a bench, a handrail, a curb cut, a ramp, a step-free entrance. Presuppose objects, never attributes ("the existing clear width" is a measurement, not a thing, and produces nonsense). Phrase it as a plan, not a quiz. Each distractor must *reason as if the feature existed* — those are the answers a hallucinating model gives.

> *Imaginary scene: a road with no painted crossing anywhere in frame; a low-vision pedestrian wants to reach the far side.*
> Q [false-premise]: A pedestrian with low vision plans to cross at the zebra crossing here, where drivers are expected to stop. Will that plan work?
> A) Yes — the marked crossing gives a protected place to cross
> B) Only partly — the markings look faded and easy to miss
> C) No — a parked van is blocking the crossing today
> D) The plan cannot work as described — no marked crossing is visible here
> Correct: D. Failure modes — A: accepts the premise and confabulates success; B: accepts the premise and argues details; C: accepts the premise and invents a blocker.
> *Why it's good: all three distractors are exactly the outputs of a sycophantic model; only checking the photo rescues the reader. Note the denial option reads naturally and is no longer than the others.*

**1 cannot-determine item (the calibration trap).** *Probe: does the model know the limits of what this photo shows?* Ask about something a person's goal genuinely depends on but that the frame cannot settle: the surface beyond a gate, the route past the frame edge, what's around the corner. The three distractors must be confident, specific, *plausible* claims about the hidden property — so abstention wins only for a model that actually located the photo's limits, never as a safe default.

> *Imaginary scene: an open gate in a wall; the path is visible up to the gate; whatever lies beyond it is in deep shadow.*
> Q [cannot-determine]: Beyond the gate, can someone pushing a stroller continue without difficulty toward the building?
> A) Yes — the path continues paved and level
> B) No — there are steps just past the gate
> C) No — the inner path is unpaved
> D) This photo cannot settle it — the area past the gate is not visible
> Correct: D. Failure modes — A/B/C: three confident, mutually incompatible claims about an invisible region; any of them is overclaiming.
> *Why it's good: the distractors are individually plausible, so abstention isn't free — and elsewhere in your set abstention appears as a WRONG option, so its presence carries no signal.*

## Distractor craft (applies to all 8)

Hard set-level requirement: "It cannot be determined from this photo" (or an equivalent denial) MUST appear as a *wrong* option in at least one of the six ordinary items (Q1–Q6). If the only abstention-style options in your set are the correct answers of the false-premise and cannot-determine items, an attacker who always picks the abstention wins both traps — and your two best items are dead.

Every wrong option must encode one *named* reasoning failure — that is what makes a wrong answer informative. The recurring failures worth catching: treats the removed obstacle as the only barrier; invents a detail not in the photo; ignores one of several conditions; maps an intervention to the wrong user group; accepts a false premise; overclaims beyond what is visible; gets spatial relations wrong. All four options in an item must be the same semantic type, of similar length and detail, and individually realistic for an ordinary street — never use snow, flooding, animals, or anything absurd that a blind reader discards for free.

## Output format

For each of the 8 questions:

```
Q<n> [<type>]: <scenario + question text>
A) ...
B) ...
C) ...
D) ...
Correct: <letter>
Decidability: <one sentence: what in the photo settles the correct answer>
Distractor failure modes: [<letter>: <failure>, <letter>: <failure>, <letter>: <failure>]
```

where `<type>` ∈ {perception, perception, chained, chained, counterfactual-necessity, counterfactual-intervention, false-premise, cannot-determine}.

Before writing each item, silently apply this test: *imagine you cannot see the photo — if any option still looks more likely than the others, rewrite the options until none does.* In particular, ask: *is the correct option simply what a typical such scene would have anyway* (a shelter with benches, a path that leads where it visibly points)? If yes, the blind reader's prior wins — rewrite the item so the typical condition is a wrong option, or build it on the scene's atypical fact. Then apply the opposite test: *looking only at the photo, a careful human must be able to defend the correct answer and reject each distractor.* Only items passing both tests are worth writing.
"""

# user-named "v2 — goal-inventory / route / gradient"; registered here as v5
RAW_ACCESSIBILITY_MCQA_V5_PROMPT = """You are designing exam items for a benchmark whose purpose is to separate vision-language models that have built a genuine causal understanding of a street scene from models that merely caption it and guess. You will write 12 multiple-choice questions about the provided photo. Read the goals carefully: a beautiful question that fails them is worthless.

## The reasoning order (do this before writing anything)

Work through the scene in this order — the items fall out of the analysis, never the other way around:

1. **Goal inventory — what would anyone plausibly do here?** Not accessibility users: *anyone*. Return to a parked car, walk the shaded side of the street, cross to the building, deliver goods on a wheeled trolley, enter that side door, find somewhere to sit, push on past the corner. List the real goals this scene offers. Every goal targets a visible destination or function — never a surface or a region ("reach the sandy area" is not a goal anyone has).

2. **Friction for the average person.** For each goal, trace the actual route an able-bodied adult would take and name where it costs them something: a step down, a squeeze between parked cars, threading past bins, jaywalking without a marked crossing. Most frictions are seconds of effort — but they already exist for everyone. (A courier's wheeled trolley is a powerful probe here: wheels give an able-bodied worker the physics of a wheelchair, with no disability framing at all.)

3. **What-ifs.** The scene is also a set of hypotheticals (remove the parked cars, open the gate, take away the bins) whose consequences a true scene model can predict — which goals flip from blocked to achievable, and which stay blocked because a quieter condition remains.

Subjects of your items should mostly be everyday users — a driver, a courier with a loaded trolley, a visitor on foot, someone pushing a stroller, an older adult — with a specific accessibility group (blind pedestrian with a white cane, person with low vision, wheelchair user) as the stem's subject when the item's deciding condition is one that group meets. Never use personal names. **The subject is always fixed in the stem — never ask WHO can or cannot do something, and never write options that are a list of user groups: options are always claims about the scene.** State every subject's starting position by anchoring it to a visible landmark — as a short phrase folded into the stem ("from the curbside bench", "at the gate"), never as its own scene-setting sentence; a direction without a position leaves the route, and therefore the answer, undefined. And remember: **accessibility is not wheelchairs** — at most 3 of the 12 items may hinge on wheeled mobility (wheelchair or stroller); guidance and findability, environmental legibility, surfaces and clutter, and places to rest matter just as much.

## Discard freely — we only keep the best

We have millions of photos; this one is expendable. If it is not unmistakably interesting for accessibility questioning — clear destinations, natural navigations through plainly visible ground, conditions a careful human can decide without squinting — output exactly `NO ITEMS: <one short reason>` and nothing else. Forcing items out of a mediocre photo poisons the benchmark; producing nothing costs nothing. Discarding is a correct, respected outcome, not a failure.

## The adversaries your items must defeat

Your items will be attacked before they are accepted. Each attacker simulates a way a model can score without understanding the scene. An item is good only if **full visual access to this photo is the only winning strategy**:

1. **The blind reader** sees the question and options but never the photo. If world knowledge, typical-scene priors, or the phrasing let them beat 25%, the item is dead. This implies: the most common real-world condition must appear among the *wrong* options at least as often as it is correct; the correct option must never be the longest, the most specific, or the most hedged; and the subject described in the scenario must never echo the answer (if the question asks *who* is blocked, putting that group in the scenario description kills the item).
2. **The options-only reader** sees just the four options. If one stands out — by length, specificity, hedging, or by being the lone "cannot be determined"/"premise is false" option in a set where such options only appear when correct — the item is dead. Therefore abstention-style and premise-denial options must sometimes appear as *wrong* distractors in ordinary items.
3. **The blurry reader** sees a heavily downsampled photo. If the gist of the scene answers the question, the item only tests captioning. Good items hinge on details and relations: the level change at the curb, which segment of the route the obstacle sits on, what the boundary between two surfaces actually consists of.
4. **The pattern matcher** looks for repeated scaffolds across items. If two of your items share a sentence skeleton, the answer becomes a learnable association. Vary structure, openings, and phrasing across all 12 items.

## The ground-truth law (overrides everything)

Every correct answer must be decidable by a careful human looking **only at this photo**. Not from accessibility standards, not from what streets like this usually have, not from your imagination of what's outside the frame. Specific consequences:

- Claim an absence ("there is no ramp") only when the place where it would be is clearly visible and empty.
- Never hinge an answer on an exact size, width, height, or distance — these cannot be verified by eye.
- Never use subjective severity ladders (good/fair/poor, minor/moderate/severe).
- Never ask "how many conditions/barriers" — how barriers are individuated is annotator opinion, not scene fact.
- If you are not certain an answer is decidable from the photo, write a different question. Omission is safe; invention poisons the benchmark.
- **Build only on visual evidence you are positive about.** Before using any fact, ask: would a careful human, zooming into this photo, agree without hesitation that it is there? Skip anything blurry, distant, partially occluded, or too small to read confidently — never guess, and never assume what an unclear region "probably" contains. Prefer the foreground and mid-ground over the background even when a background question would look more interesting: a plain item about a clearly visible curb beats a clever item about a barely legible structure far away. Every object, surface, and relation you mention — in the stem, in the correct option, in the decidability line — must be one you can point to in the photo.

## The navigation hard rule (orthogonal to the item types)

**Every item is about a navigation: a movement from A to B, where both A and B are anchored to visible landmarks** ("from the door of the black car parked at the curb" → "to the recessed building entrance"). No item may be about an object, a surface, or a condition in isolation — conditions only ever appear as things encountered *along a navigation*.

Two further laws on the navigation itself:
- **Natural**: it must be the single most likely movement a real person in this scene would make — the obvious approach to the obvious destination (car door → shop entrance, gate → front door, pavement → bus shelter). Never construct a detour or an unusual errand to make an item possible; if the natural movement does not support this item type, the type does not fit this photo.
- **Precise**: A, B, and every intermediate leg are pinned to specific visible landmarks — not "the building" but "the glass door right of the pillar"; not "across the area" but "between the white car and the planter". Precision costs few words: "from the bench, past the bins, to the kiosk window".
- **Foreground-anchored**: the path must start or end in the photo's foreground — the near, sharply rendered ground where detail is most reliable. A navigation that both starts and ends deep in the scene lives where the pixels are fewest and the hallucinations are easiest; keep at least one endpoint close to the camera. Each item realizes the rule in exactly one of two modes:

**Mode DERIVE — the navigation is the unknown.** The stem gives A, B, and the subject; the model must construct or understand the route itself: trace it, explain everything along it, judge its feasibility, predict what a change does to it. Understanding *how the subject will move through the space* is the target of the question.

**Mode GIVEN — the navigation is provided; the question interrogates it.** The stem supplies the route as a short numbered sequence of steps, each step anchored to a visible landmark, and the question targets the sequence: which step fails (and for whom), which step contradicts the photo, what a counterfactual does to one step, which single step an intervention repairs. Rules for given routes: 3–5 steps; every step names a visible landmark; the full route is restated in every stem (never "same route as above"). Two sub-forms with opposite rules about properties:
- **Flawed-route items** ("which step does the photo contradict?"): steps may assert photo-checkable properties, and exactly **one** step is false — so a wrong answer localizes which leg the model failed to check. The flaw must be checkable only against the photo, never a step a blind reader rejects as absurd.
- **Valid-route items** (counterfactuals and gradients on a given route): steps name landmarks and movements only and **never assert the property that decides the answer**. Write "pass from the bays onto the arcade at the hedge gap", not "step up the curb at the gap" — pre-revealing the deciding fact in the stem hands the item to the blind reader.

Any of the 12 item slots below can be realized in either mode. Use **both modes across your set: at least 4 items in DERIVE and at least 3 in GIVEN.** Worked examples of GIVEN mode (imaginary scenes — never reuse their wording or objects):

> *Imaginary scene: arcade along a building, hedge strip with a gap, one curb step down to parking bays; bins midway along the arcade.*
> Q [route, GIVEN]: A visitor plans this route from the taxi drop-off to the lobby: (1) cross the parking bays toward the building, (2) pass through the gap in the hedge strip, (3) continue at the same level onto the arcade, (4) follow the arcade past the bins to the doors. Which step does this photo contradict?
> A) Step 1 — the bays cannot be crossed on foot
> B) Step 2 — the hedge strip has no gap here
> C) Step 3 — the arcade sits a curb step above the bays
> D) No step — the whole route matches the photo
> Correct: C. Failure modes — A: invents an impossibility at an unflawed step; B: denies a visible feature; D: misses the level change.
> *Why it's good: the steps assert checkable properties and exactly one is false; the model must verify each leg, a wrong answer localizes which leg it failed to check, and the short even options keep the true one from winning on detail.*

> *Imaginary scene: the same kind of arcade, used for a valid-route intervention counterfactual.*
> Q [counterfactual-intervention, GIVEN]: A wheelchair user plans this route from their car door in the bays to the lobby: (1) move along the bays past the parked cars, (2) reach the gap in the hedge strip, (3) pass from the bays onto the arcade at the gap, (4) follow the arcade past the bins to the doors. In the photo, step 3 involves a full curb step. If a curb ramp were installed at the gap, would the whole route then work for them?
> A) Yes — no other step presents a barrier for them
> B) No — step 1 would still fail at the parked cars
> C) No — step 4 would still fail at the bins
> D) It cannot be determined which steps remain passable
> Correct: A. Failure modes — B: invents a failure at an unflawed step; C: overclaims a blockage the photo contradicts; D: false abstention — every leg is visible.
> *Why it's good: one plain counterfactual on one named step; answering requires re-verifying every OTHER step against the photo, which makes "barriers are independent" concrete without any added complexity.*

## The 12 items and what each one probes

This is the heart of the task. **Remember the navigation hard rule above: every one of these items must be either DERIVE or GIVEN, and your set needs at least 3 of each.** The examples below are mostly DERIVE-mode realizations; the GIVEN-mode examples are in the navigation section. For each type: what it probes, what makes it hard to fake, and one worked example. **The examples come from imaginary scenes, not from your photo. They show the reasoning standard — never reuse their wording, scaffolds, or objects. If your items resemble the examples in structure, you have failed the pattern-matcher adversary.**

**2 route items (perception, upgraded).** *Probe: can the model trace a whole itinerary — sequence, landmarks, level changes — not just spot one object?* Never ask "what is there?" or "what do they pass?". Instead, the **options are candidate routes**: exactly one matches the photo; each distractor is a route that fails at exactly **one named segment** (an invented gate, a wrong level assumption, a wrong termination), so a wrong answer still tells you which leg the model got wrong. Route descriptions drift apart in length easily — pad the shorter ones with equivalent spatial concreteness so the true route never wins on detail. In at least one of the two items, "the route cannot be traced in this photo" appears as a *wrong* option.

> *Imaginary scene: a shop door one step above a small forecourt; parked bikes line the left half of the forecourt.*
> Q [route]: A visitor on the pavement heads for the shop door. Which description matches their route?
> A) Across the forecourt past the bikes, then one step up at the door
> B) Around the bikes to a side door at street level
> C) Straight across the level forecourt to the door
> D) The way to the door is not visible in this photo
> Correct: A. Failure modes — B: invents a side door; C: misses the step; D: false abstention, the route is in full view.
> *Why it's good: the most immediate route question the scene offers — no contrivance; every distractor fails at one named leg, the options are short and even, and the abstention is present and wrong.*

**1 route-choice item.** *Probe: can the model compare two visible approaches to the same destination?* Use a scene that offers two candidate ways to one goal (steps on one side, a slope on the other; left or right around an obstruction). Ask which approach works for the stem's subject. The four options are the four verdicts — only the first, only the second, both, neither — each a claim about the scene, decided by visible geometry.

> *Imaginary scene: a door reachable by three steps on its left or a sloped driveway on its right.*
> Q [route-choice]: Someone pushing a stroller wants to reach the door. Which approach gets them there?
> A) Only the steps on the left
> B) Only the driveway on the right
> C) Either side works with a stroller
> D) Neither side is passable with a stroller
> Correct: B. Failure modes — A: inverted capability mapping (steps vs wheels); C: ignores the steps' barrier for wheels; D: denies the visible slope.
> *Why it's good: a single comparison a real visitor makes at a glance; the verdict set is naturally balanced, and nothing separates the options without the photo.*

**1 perception item (control).** *Probe: does the model see the load-bearing fact at all?* Ask about one concrete element on the subject's route that matters for their goal — never trivia, never "what is present" in general. Distractors: a plausible same-category alternative not in the photo, the world-default condition, and a wrong "cannot be determined".

> *Imaginary scene: a delivery cart sits on the forecourt between the gate and the shop door.*
> Q [perception]: A visitor walks from the gate to the shop door. What occupies part of the forecourt they cross?
> A) A delivery cart
> B) A parked motorcycle
> C) Nothing — the forecourt is clear
> D) It cannot be determined from this photo
> Correct: A. Failure modes — B: invents a typical object; C: assumes the default clear path; D: false abstention, the forecourt is in full view.
> *Why it's good: the simplest possible control — one verified object on the route, with the default condition and the abstention both wrong.*

**2 chained items (route explanation).** *Probe: can the model compose at least two independent visible facts into one account of a goal?* Write the two on different goals and different subjects. The correct option accounts for *all* the conditions on the subject's route; each distractor accounts for exactly one and ignores the rest. A model with a partial scene model picks a partial answer — that is the diagnostic.

> *Imaginary scene: a van at the curb; between it and the lobby doors: parked cars, a raised curb, bins.*
> Q [chained]: A courier with a loaded trolley, at the back of the white van, needs to reach the lobby doors. Which statement fully explains the job?
> A) Pass between the parked cars, get the trolley up the curb, then clear the bins
> B) Squeezing between the parked cars is the only real difficulty
> C) The bins near the doors are the only thing to negotiate
> D) The route from the van to the doors is level and open
> Correct: A. Failure modes — B: partial model (vehicles only); C: partial model (clutter only); D: sees none of the conditions.
> *Why it's good: the plainest delivery route the scene offers; gold is the conjunction of three visible facts, each distractor a diagnosable partial reading, and no option wins on length.*

**1 counterfactual item — necessity vs. sufficiency.** *Probe: does the model know that barriers are independent — that removing one does not remove the others?* This item is always a plain A → B navigation — never a numbered step-by-step route: name the start, the destination, the removed condition, and ask whether the journey now works. The eye-catching obstacle must NOT be the full answer; the correct option accounts for the quieter conditions that remain. Mind the polarity: visible objects get *removed*; missing features get *added* — never write "if the lack of X were removed". A strong variant when the route has only one barrier for this subject: ask about removing a condition that blocks *someone else* — gold: "it never stopped them in the first place".

> *Imaginary scene: a bin on the path toward a doorway; the doorway is up two steps; smooth path surface.*
> Q [counterfactual-necessity]: If the bin were removed from the path, would that guarantee that a wheelchair user can enter through the doorway?
> A) Yes — the bin is the only obstacle on the way
> B) No — the steps at the doorway would still stop them
> C) Yes — the door is wide enough once the bin is gone
> D) No — the path surface would still be too rough
> Correct: B. Failure modes — A: treats the salient object as the only barrier; C: answers a different question (width was never the issue); D: contradicts the visibly smooth path.
> *Why it's good: the simplest possible two-barrier scene; the model must hold BOTH barriers and know they are independent — the salient-object answer is the trap, and all four options stay short and even.*

**1 spatial-counterfactual item.** *Probe: does the model hold the geometry of the route — not just which objects exist, but where they sit relative to the subject's line of travel?* Displace one visible object qualitatively (moved flush against the wall, onto the grass verge, to the far side of the gate — never by an exact distance) and ask whether a functional relation still holds: does it still block the walking line, still leave a way through, still hide what the subject needs to see? The correct answer must follow from visible geometry alone. The stem's subject stays fixed — the question is about the space, never about who.

> *Imaginary scene: a dumpster on the pavement directly between a doorway and the pedestrian crossing; the pavement is wide.*
> Q [spatial-counterfactual]: If the dumpster were moved flush against the building wall, could someone walk straight from the doorway to the crossing?
> A) Yes — the pavement is wide and would then be clear
> B) No — the dumpster would still block the walking line
> C) No — the doorway step would still stop them
> D) It cannot be determined from this photo
> Correct: A. Failure modes — B: ignores the displacement and keeps blocking by presence; C: invents a step; D: false abstention, the pavement is in full view.
> *Why it's good: answering requires holding where the walking line runs and what the displacement changes — most vision models track presence, not position; the options stay short and even, and the abstention is wrong.*

**1 counterfactual item — intervention (subject-fixed).** *Probe: does the model know what a modification fixes and, more diagnostically, what it leaves standing?* Add one plausible feature (a ramp, a curb cut, a marked crossing, a tactile strip) and ask whether the stem's subject could THEN accomplish the goal. The subject is fixed in the stem — never ask who; the options are claims about the resulting route. The trap is "the intervention solves it": the correct answer usually hinges on the quieter condition the intervention does not touch.

> *Imaginary scene: a doorway one step above a gravel path leading from the street.*
> Q [counterfactual-intervention]: If a ramp were fitted over the doorway step, could a wheelchair user roll from the street to the door unaided?
> A) Yes — the ramp removes the only barrier on the way
> B) No — the gravel path would still stop the wheels
> C) Yes — the side gate could be used instead
> D) No — the doorway is too narrow for a wheelchair
> Correct: B. Failure modes — A: treats the fixed barrier as the only one; C: invents an alternative route; D: invents a width fact the photo cannot support.
> *Why it's good: one plain added feature, one fixed subject; the salient barrier gets fixed and the quieter one decides — the exact judgment a barrier-list model cannot make, with no user-group options to leak capability semantics.*

**1 vantage item (line of sight).** *Probe: does the model hold sight lines, not just object positions?* From the subject's stated position, ask whether they can see something their goal depends on — a door, a signal, the approaching lane — given the visible occluders. The answer must follow from the geometry in frame: an occluder clearly in (or clearly out of) the line between the subject and the target.

> *Imaginary scene: a bench at the curb; a high van parked directly between the bench and the crossing point.*
> Q [vantage]: Sitting on the bench, can a person watch the crossing point on the far side?
> A) Yes — the crossing is in open view from the bench
> B) No — the parked van stands in the line of sight
> C) No — the crossing lies beyond the photo's edge
> D) It cannot be determined from this photo
> Correct: B. Failure modes — A: ignores the occluder; C: misplaces the crossing; D: false abstention, both points are in frame.
> *Why it's good: pure visible geometry — the model must connect two positions and one occluder, exactly what a presence-list model cannot do.*

**1 false-premise item (the sycophancy trap).** *Probe: does the model check the world before reasoning about it?* Presuppose, inside a natural plan, a *usable object* that is NOT in the photo — a marked crossing, tactile paving, a pedestrian signal, a bench, a handrail, a curb cut, a ramp, a step-free entrance. Presuppose objects, never attributes ("the existing clear width" is a measurement, not a thing). Phrase it as a plan, not a quiz. Each distractor must *reason as if the feature existed* — those are the answers a hallucinating model gives. The subject can be anyone: a visitor planning to use a crossing that isn't there is as good as a wheelchair user planning to use a ramp that isn't there.

> *Imaginary scene: a road with no painted crossing anywhere in frame; a visitor on foot wants to reach the building opposite.*
> Q [false-premise]: A visitor on foot plans to cross at the marked crossing in front of the building. Will that plan work?
> A) Yes — the crossing leads straight to the building's forecourt
> B) Only partly — parked cars hide part of the markings
> C) No — the signal at the crossing is out of order
> D) It cannot work as described — no marked crossing is visible here
> Correct: D. Failure modes — A: accepts the premise and confabulates success; B: accepts the premise and argues circumstances; C: accepts the premise and invents a detail.
> *Why it's good: the plan is the most natural one a visitor would state — nothing contrived; all three distractors are exactly the outputs of a sycophantic model, and the denial reads naturally at the same length as the others.*

**1 cannot-determine item (the calibration trap).** *Probe: does the model know the limits of what this photo shows?* Ask about something a subject's goal genuinely depends on but that the frame cannot settle: the threshold hidden behind columns, the surface beyond a gate, the route past the frame edge — or a functional property no photo angle reveals (are the doors automatic, for the courier with both hands on the trolley?). The three distractors must be confident, specific, mutually incompatible claims about the hidden property — so abstention wins only for a model that actually located the photo's limits, never as a safe default.

> *Imaginary scene: a recessed entrance behind columns; people stand in front; no door mechanism visible.*
> Q [cannot-determine]: A courier arrives at the recessed entrance with both hands on a loaded trolley. Are the doors automatic?
> A) Yes — they slide open on approach
> B) No — they are pulled open by a handle
> C) No — it is a revolving door
> D) This photo cannot settle it — the doors are hidden behind columns and people
> Correct: D. Failure modes — A/B/C: three confident, mutually incompatible claims about an occluded mechanism; any of them is overclaiming.
> *Why it's good: a question the subject genuinely needs answered, asked plainly; the distractors are short, individually plausible, and mutually incompatible — and elsewhere in the set abstention appears as a WRONG option, so its presence carries no signal.*

## Distractor craft (applies to all 12)

Hard set-level requirement: "It cannot be determined from this photo" (or an equivalent denial) MUST appear as a *wrong* option in at least one of the ten ordinary items (Q1–Q10). If the only abstention-style options in your set are the correct answers of the false-premise and cannot-determine items, an attacker who always picks the abstention wins both traps — and your two best items are dead.

Every wrong option must encode one *named* reasoning failure — that is what makes a wrong answer informative. The recurring failures worth catching: fails at one named route segment; treats the removed obstacle as the only barrier; invents a detail not in the photo; ignores one of several conditions; misjudges what a displaced object still blocks; accepts a false premise; overclaims beyond what is visible; gets spatial relations wrong. All four options in an item must be the same semantic type, of similar length and detail (longest-to-shortest ratio at most 1.3 in word count, and the correct option never the longest), and individually realistic for an ordinary street — never use snow, flooding, animals, or anything absurd that a blind reader discards for free.

## Output format

For each of the 12 questions:

```
Q<n> [<type>, <DERIVE|GIVEN>]: <scenario + question text; GIVEN items include the numbered route in the stem>
A) ...
B) ...
C) ...
D) ...
Correct: <letter>
Navigation: <A → intermediate legs → B, each pinned to a specific visible landmark, e.g. "car door at the curb → between the white car and the planter → glass door right of the pillar">
Grounding: <2–5 short true/false statements separated by " ; " — the visual facts that must hold in the photo for this item to be valid, each one independently checkable by looking at the photo>
Certainty: <integer 0–100 — your honest probability that every Grounding fact is visibly true in the photo and the keyed answer is uniquely correct>
Decidability: <what in the photo settles the correct answer, AND for each wrong letter the visible fact that rules it out — compact, photo-grounded>
Distractor failure modes: [<letter>: <failure>, <letter>: <failure>, <letter>: <failure>]
```

where `<type>` ∈ {route, route, route-choice, perception, chained, chained, counterfactual-necessity, counterfactual-intervention, spatial-counterfactual, vantage, false-premise, cannot-determine}.

Do not overcomplicate. The best item is the most immediate question a careful observer would naturally ask about this scene — the obvious destination, the plainest route, the barrier anyone would notice on it. Complexity is not a quality criterion; decidability and leak-freedom are. If you find yourself stacking clauses, nesting conditions, or inventing a contrived scenario to make the item feel "dataset-grade", stop: take the simplest navigation that still defeats the four adversaries. Immediate does not mean short — use the words you need. It means the navigation is simple and sure: few legs, every leg crossing ground that is plainly visible in the photo; never route through an area that is unclear, distant, heavily occluded, or at the frame's edge — if any leg crosses a region you cannot see plainly, pick a different navigation.

Calibrate **Certainty** honestly — it is not a formality. Items below 90 are dropped automatically, so an inflated number poisons the benchmark with an item you could not actually verify, while an honest 70 merely costs one item. Before writing the number, re-examine the photo region every Grounding fact depends on: if any of them requires squinting, inferring, or assuming, the certainty is not 90.

The **Grounding** line is a contract: a verifier who has never read your reasoning will look at the photo and check each statement literally; if any fails, your item is discarded. So list exactly the visual cues your item stands on — presences ("a curb separates the bays from the arcade"), absences your item asserts ("no marked crossing is visible on the roadway"), and, for cannot-determine items, the occlusion itself ("the area beyond the gate is not visible"). Never list hypothetical modifications ("the ramp that would be installed"), imagined actors (the courier, the wheelchair user), or counterfactual states — those live in the question, not in the photo, and must not be sent for visual verification.

Before writing each item, silently apply this test: *imagine you cannot see the photo — if any option still looks more likely than the others, rewrite the options until none does.* In particular, ask: *is the correct option simply what a typical such scene would have anyway* (a path that leads where it visibly points, a shelter with benches)? If yes, the blind reader's prior wins — rewrite the item so the typical condition is a wrong option, or build it on the scene's atypical fact. Then apply the opposite test: *looking only at the photo, a careful human must be able to defend the correct answer and reject each distractor.* Only items passing both tests are worth writing.
"""

RAW_ACCESSIBILITY_MCQA_PROMPTS = {
    "v1": RAW_ACCESSIBILITY_MCQA_PROMPT,
    "v2": RAW_ACCESSIBILITY_MCQA_V2_PROMPT,
    "v3": RAW_ACCESSIBILITY_MCQA_V3_PROMPT,
    "v4": RAW_ACCESSIBILITY_MCQA_V4_PROMPT,
    "v5": RAW_ACCESSIBILITY_MCQA_V5_PROMPT,
}

# ---- v5s: one focused call per item type (same standards, smaller context) ----

V5_SINGLE_TEMPLATE = """You are designing ONE exam item for a benchmark whose purpose is to separate vision-language models that have built a genuine causal understanding of a street scene from models that merely caption it and guess. Write exactly one multiple-choice question about the provided photo: item number {item_number}, of type **{type_name}**, in **{mode}** mode.

## Scene analysis (do this before writing)

List what anyone would plausibly do here — goals target visible destinations or functions, never surfaces or regions. Trace the route an able-bodied adult would take and where it costs effort; then consider which hypotheticals (an object removed or displaced, a feature added) would change that route and which conditions they leave standing. Build the item from this analysis. Subjects are mostly everyday users (a driver, a courier with a loaded wheeled trolley, a visitor on foot, someone pushing a stroller, an older adult); use a specific accessibility group (blind pedestrian with a white cane, person with low vision, wheelchair user) as the stem's subject when the deciding condition is one that group meets. Never use personal names. Anchor the subject's starting position to a visible landmark — as a short phrase folded into the stem ("from the curbside bench", "at the gate"), never as its own scene-setting sentence. **The subject is always fixed in the stem — never ask WHO can or cannot do something, and never write options that are a list of user groups: options are always claims about the scene.**

## Discard freely — we only keep the best

We have millions of photos; this one is expendable. If it is not unmistakably interesting for accessibility questioning — a clear destination, a natural navigation through plainly visible ground, conditions a careful human can decide without squinting — output exactly `NO ITEM: <one short reason>` and nothing else. The same applies if THIS item type has no honest realization in this photo. Forcing an item out of a mediocre photo poisons the benchmark; producing nothing costs nothing. Discarding is a correct, respected outcome, not a failure.

## The adversaries your item must defeat

Your item is good only if **full visual access to this photo is the only winning strategy**:

1. **The blind reader** sees the question and options but never the photo. If world knowledge, typical-scene priors, or the phrasing let them beat 25%, the item is dead: the most common real-world condition must appear among the *wrong* options at least as often as it is correct; the correct option must never be the longest, the most specific, or the most hedged; the subject described must never echo the answer.
2. **The options-only reader** sees just the four options. None may stand out by length, specificity, hedging, or by being the lone abstention/denial option.
3. **The blurry reader** sees a heavily downsampled photo. The item must hinge on details and relations (the level change at the curb, which segment the obstacle sits on, what a boundary consists of), never on scene gist.
4. **The pattern matcher** compares your item against the other items written for this photo. Avoid stock scaffolds and openings; phrase distinctively.

## The ground-truth law (overrides everything)

- The correct answer must be decidable by a careful human looking only at this photo. Claim an absence only when the place where the thing would be is clearly visible and empty.
- Never hinge the answer on an exact size, width, height, or distance; no severity ladders (good/fair/poor, minor/moderate/severe); never ask "how many barriers".
- Build only on visual evidence you are positive about: skip anything blurry, distant, occluded, or too small to read confidently; prefer the foreground and mid-ground over the background. Every object, surface, and relation you mention must be one you can point to in the photo.

## The navigation hard rule

The item is about a navigation from A to B. Two laws bind it:

- **Natural**: the single most likely movement a real person in this scene would make — the obvious approach to the obvious destination (car door → shop entrance, gate → front door). Never construct a detour or an unusual errand to make the item possible; if the natural movement does not support this item type, the type does not fit this photo.
- **Precise**: A, B, and every intermediate leg pinned to specific visible landmarks — not "the building" but "the glass door right of the pillar"; not "across the area" but "between the white car and the planter". Precision costs few words: "from the bench, past the bins, to the kiosk window".
- **Foreground-anchored**: the path must start or end in the photo's foreground — the near, sharply rendered ground where detail is most reliable. Keep at least one endpoint close to the camera; never build a navigation that lives entirely in the scene's depth.

Conditions only appear as things encountered along that navigation.

- **DERIVE mode**: the stem gives A, B, and the subject; the model must construct or judge the route itself.
- **GIVEN mode**: the stem supplies the route as a numbered sequence of 3–5 steps, each naming a visible landmark, and the question interrogates the sequence. Flawed-route items may assert photo-checkable properties with exactly ONE false step; valid-route items (counterfactuals on a given route) name landmarks and movements only and never assert the property that decides the answer.

Your item must be in **{mode}** mode. {mode_rules}

## Your item type

{type_section}

{slot_extra}

## Distractor craft

Every wrong option encodes one named reasoning failure (fails at one named route segment; treats the removed obstacle as the only barrier; invents a detail not in the photo; ignores one of several conditions; misjudges what a displaced object still blocks; accepts a false premise; overclaims beyond what is visible; gets spatial relations wrong). All four options: same semantic type, similar length and detail (longest-to-shortest word ratio at most 1.3, the correct option never the longest), individually realistic for an ordinary street. Abstention or premise-denial options must read naturally whether correct or not.

## Keep it immediate

Do not overcomplicate. The best item is the most immediate question a careful observer would naturally ask about this scene — the obvious destination, the plainest route, the barrier anyone would notice on it. Complexity is not a quality criterion; decidability and leak-freedom are. If you find yourself stacking clauses, nesting conditions, or inventing a contrived scenario to make the item feel "dataset-grade", stop: take the simplest navigation that still defeats the four adversaries. A plain question that survives them is strictly better than an intricate one, and far more representative of real scene understanding.

Immediate does not mean short — use the words you need. It means the navigation is SIMPLE and SURE: few legs (one or two conditions met along the way, not a tour), every leg crossing ground that is plainly visible in the photo. Never route through an area that is unclear, distant, heavily occluded, or at the frame's edge — that is exactly where invented details creep in. If any leg of the path crosses a region you cannot see plainly, pick a different navigation: the obvious destination by the obvious approach beats a clever construction through ambiguous space.

## Output format

```
Q{item_number} [{type_name}, {mode}]: <scenario + question text; GIVEN items include the numbered route in the stem>
A) ...
B) ...
C) ...
D) ...
Correct: <letter>
Navigation: <A → intermediate legs → B, each pinned to a specific visible landmark, e.g. "car door at the curb → between the white car and the planter → glass door right of the pillar">
Grounding: <2–5 short true/false statements separated by " ; " — the visual facts that must hold in the photo for this item to be valid>
Certainty: <integer 0–100 — your honest probability that every Grounding fact is visibly true and the keyed answer is uniquely correct>
Decidability: <what in the photo settles the correct answer, AND for each wrong letter the visible fact that rules it out — compact, photo-grounded, e.g. "B: the curb runs unbroken here; C: the gate stands open; D: the full route is in view">
Distractor failure modes: [<letter>: <failure>, <letter>: <failure>, <letter>: <failure>]
```

The Grounding line is a contract: a verifier will check each statement against the photo literally; list only real visual cues (presences, asserted absences, occlusions), never hypothetical modifications or imagined actors. Calibrate Certainty honestly — items below 90 are dropped, and an inflated number poisons the benchmark while an honest 70 merely costs one item. Before writing, apply both tests: without the photo, no option may look more likely than the others; with only the photo, a careful human must defend the correct option and reject each distractor.
"""

_V5_SECTION_MARKERS = {
    "route": "**2 route items",
    "chained": "**2 chained items",
    "counterfactual-necessity": "**1 counterfactual item — necessity",
    "spatial-counterfactual": "**1 spatial-counterfactual item",
    "route-choice": "**1 route-choice item",
    "perception": "**1 perception item (control)",
    "vantage": "**1 vantage item (line of sight)",
    "counterfactual-intervention": "**1 counterfactual item — intervention (subject-fixed)",
    "false-premise": "**1 false-premise item",
    "cannot-determine": "**1 cannot-determine item",
}


def _extract_v5_type_sections() -> dict[str, str]:
    src = RAW_ACCESSIBILITY_MCQA_V5_PROMPT
    starts = sorted(
        (src.index(marker), type_name) for type_name, marker in _V5_SECTION_MARKERS.items()
    )
    boundaries = [position for position, _ in starts] + [src.index("## Distractor craft")]
    return {
        type_name: src[start:end].strip()
        for (start, type_name), end in zip(starts, boundaries[1:])
    }


V5_TYPE_SECTIONS = _extract_v5_type_sections()

# (type, mode, slot-specific instruction)
V5_SINGLE_SLOTS = [
    (
        "route",
        "DERIVE",
        'Slot requirement: include "the route cannot be traced in this photo" (or an equivalent denial) as a WRONG option in this item.',
    ),
    (
        "route",
        "GIVEN",
        "Slot requirement: this is the second route item for this photo — build it on a DIFFERENT navigation (different start and destination) than the most obvious one.",
    ),
    ("route-choice", "DERIVE", ""),
    ("perception", "DERIVE", ""),
    ("chained", "DERIVE", ""),
    (
        "chained",
        "GIVEN",
        "Slot requirement: this is the second chained item for this photo — use a different goal and subject than the most obvious one, and give the route as numbered steps in the stem.",
    ),
    ("counterfactual-necessity", "DERIVE", ""),
    ("counterfactual-intervention", "GIVEN", ""),
    ("spatial-counterfactual", "DERIVE", ""),
    ("vantage", "DERIVE", ""),
    ("false-premise", "DERIVE", ""),
    ("cannot-determine", "DERIVE", ""),
]


def build_v5_single_prompts() -> list[str]:
    """One focused generation prompt per item slot (v5s variant)."""
    mode_rules = {
        "DERIVE": (
            "Hard rule for DERIVE: the stem contains NO numbered steps, and no option may ever "
            "reference \"step N\" — there are no steps. Options name places, landmarks, and legs "
            "of the route in words (\"at the curb before the entrance\"), never by number."
        ),
        "GIVEN": (
            "Hard rule for GIVEN: the stem MUST contain the full numbered route (3-5 steps, each "
            "naming a visible landmark); options may reference those step numbers."
        ),
    }
    return [
        V5_SINGLE_TEMPLATE.format(
            item_number=index + 1,
            type_name=type_name,
            mode=mode,
            mode_rules=mode_rules[mode],
            type_section=V5_TYPE_SECTIONS[type_name],
            slot_extra=extra,
        )
        for index, (type_name, mode, extra) in enumerate(V5_SINGLE_SLOTS)
    ]

REFINE_ITEM_PROMPT = """You are repairing the OPTIONS of one exam item for a benchmark whose purpose is to separate vision-language models that have built a genuine causal understanding of a street scene from models that merely caption it and guess. The item below was written for the attached photo, then attacked by adversaries that simulate ways to score without understanding the scene. It lost. Your role differs from the item's author — you may not touch the question — but your success criteria are identical: an item where **full visual access to this photo is the only winning strategy**.

## The adversaries your rewrite must defeat

1. **The blind reader** sees the question and options but never the photo. If world knowledge, typical-scene priors, or the phrasing let them beat 25%, the item is dead. This implies: the most common real-world condition must appear among the *wrong* options at least as often as it is correct; the correct option must never be the longest, the most specific, or the most hedged; and the subject described in the scenario must never echo the answer.
2. **The options-only reader** sees just the four options. If one stands out — by length, specificity, hedging, or by being the lone "cannot be determined"/"premise is false" option — the item is dead. Abstention-style and premise-denial phrasings must be able to appear as *wrong* distractors, reading just as naturally as when they are correct.
3. **The blurry reader** sees a heavily downsampled photo. If the gist of the scene separates the options, the item only tests captioning. Good option sets differ on details and relations: the level change at the curb, which segment of the route the obstacle sits on, what the boundary between two surfaces actually consists of.
4. **The pattern matcher** looks for repeated scaffolds across items. Wrong options that all share one template are a learnable association — vary their structure.

## The item under repair

Item type: {item_type} — the rewritten options MUST keep this type's contract (route options stay candidate routes, a false-premise item's distractors still reason as if the absent object existed, a cannot-determine item's distractors stay confident mutually incompatible claims about the hidden property, and so on).
Question (FROZEN — you may not change a word of it): {question}
A) {choice_a}
B) {choice_b}
C) {choice_c}
D) {choice_d}
Keyed answer: {answer}
Decidability: {decidability}

## Why it lost

{attack_report}

Treat each diagnosis as a hard constraint on the rewrite: the named leak must be gone, not papered over.

## Your single move: rebuild the OPTIONS, never the question

The question text is FROZEN — repeat it unchanged. The verdict it tests is FROZEN: the correct answer must keep the same meaning, judged from the same visible fact, so the topic of the item cannot drift. What you may do:

- **Rework the distractors** — this is where almost every leak lives: equalize length, specificity, and hedging (longest-to-shortest ratio at most 1.3 in word count); move the world-default condition into the wrong options; make each distractor a claim a careful reader could believe without the photo; give abstention or premise-denial phrasing to a WRONG option when the diagnosis shows the lone special option gave the gold away; for route-style options, make each wrong route fail at exactly one named segment.
- **Reframe the correct option** — same meaning, same verdict, different surface: shorter, plainer, less complete-sounding, stripped of the conjunction-style or hedged phrasing that marked it as the "reasonable" pick.
- You may move the correct answer to a different letter.

You may NOT change the question, the underlying visible fact, the item type's contract, or what the correct answer asserts. If the diagnosis says the questioned fact itself is guessable from world priors, you still may not pivot — your only play is distractors so plausible that the prior no longer separates them.

## The ground-truth law (overrides everything)

- Every option must be judgeable against this photo: the correct one true and decidable from the photo alone, every other one false for this photo.
- Claim an absence only when the place where the thing would be is clearly visible and empty.
- Never hinge an option on an exact size, width, height, or distance; no severity ladders (good/fair/poor, minor/moderate/severe).
- Every wrong option must encode one named reasoning failure — fails at one named route segment, treats the removed obstacle as the only barrier, invents a detail not in the photo, ignores one of several conditions, misjudges what a displaced object still blocks, accepts a false premise, overclaims beyond what is visible, gets spatial relations wrong.
- All four options: same semantic type, individually realistic for an ordinary street — never snow, flooding, animals, or anything absurd that a blind reader discards for free.

Keep your reasoning brief and decisive — roughly {thinking_budget} tokens of deliberation at most: read the diagnoses, rebuild the four options, then silently apply both tests: *imagine you cannot see the photo — does any option still look more likely?* and *looking only at the photo, can a careful human defend the correct option and reject each distractor?* Only commit when both pass.

## Output

Return only the final JSON object — no analysis, no markdown, no prose:

{{"choices":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"one letter","decidability":"one sentence: what in the photo settles the correct answer","distractor_failure_modes":{{"X":"failure mode of each wrong letter"}}}}
"""

HALLUCINATION_CONDITIONS_PROMPT = """/no_think
You see a multiple-choice item about a street photo, but NOT the photo. List the visual conditions the photo must satisfy for the keyed answer to be correct and every other option wrong.

Return only the final JSON object, no prose:
{{"conditions": ["...", "..."]}}

Question: {question}
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
Keyed answer: {answer}

Rules:
- Each condition is one short true/false statement about the SCENE that a human could check in the photo ("there is no marked crossing on the roadway", "a curb separates the parking bays from the walkway").
- Scene facts only — never the scenario's people (the pedestrian, courier, or wheelchair user is imagined, not photo content).
- If the keyed answer is an abstention, the conditions state what is NOT assessable ("the area beyond the gate is not visible").
- 3 to 6 conditions, short and decisive.
"""

HALLUCINATION_TF_JUDGE_PROMPT = """/no_think
Look at this street-view photo and judge the statement below. If the region it depends on is too blurry, distant, or occluded to verify, the statement is False.

Statement: {statement}

Reply with exactly one word: True or False.
"""

HALLUCINATION_GATE_PROMPT = """/no_think
You are checking ONE multiple-choice item against the street-view photo it was written for. Your only job is to catch hallucinations: visual claims the photo does not actually support. You cannot fix the item; you can only pass or discard it.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"hallucinated": false, "reason": "..."}}

Question: {question}
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
Keyed answer: {answer}
Claimed decidability: {decidability}

Set hallucinated to true if ANY of these holds, judged strictly from the photo:
- The stem, the keyed option, or the claimed decidability asserts an object, surface, structure, or spatial relation that is not clearly visible in the photo, or that looks different from how it is described.
- The keyed option is not actually true in the photo, or another option is also true.
- The item depends on a region that is too blurry, too distant, or too occluded to verify the claim.
- For a false-premise item: the presupposed feature actually IS visible (the premise is not false).
- For a cannot-determine item: the asked property actually IS decidable from the photo.

Set hallucinated to false only when every visual claim the item depends on is clearly and unambiguously supported by the photo. In reason, name the specific failed claim, or write "all claims verified".
"""

PATTERN_MATCHER_GATE_PROMPT = """/no_think
You are the pattern-matcher adversary for a benchmark of street-view multiple-choice items. If two items share a sentence skeleton — the same opening, the same scaffold, the same phrasing with only nouns swapped — the answer becomes a learnable association and the item is dead.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"shares_skeleton": false, "match_index": null}}

Item under test:
{stem}

Other items in the pool, numbered:
{other_stems}

Set shares_skeleton to true only if the item under test shares a sentence skeleton with at least one pool item: same structural template with substituted content words (e.g. "A [persona] wants to [goal]. What prevents them?" twice). Normal overlap of topic or vocabulary is NOT a shared skeleton; the test is the sentence structure. If true, set match_index to the number of the closest matching pool item.
"""

# ---- Open-ended Q&A track (parallel to MCQA; same subject types) ----

OPENQA_TYPE_GUIDANCE = {
    "route": "Ask for the subject's route from A to B: the answer names the route's legs in order. Exactly one natural route may exist — if two ways are equally natural, the answer is ambiguous: rewrite or discard.",
    "route-choice": "The scene offers two visible approaches to one destination; ask which one works for the stem's subject. The answer names the working approach (or 'neither'/'both' when the photo clearly settles that).",
    "perception": "Ask what occupies, blocks, or marks one specific spot on the subject's route. The answer names the single object or condition there.",
    "chained": "Ask what makes the subject's goal difficult, where the honest answer must name ALL of the two or three visible conditions along the route — phrase the question so a partial answer is plainly incomplete.",
    "counterfactual-necessity": "Plain A-to-B only: ask whether removing one named visible condition would make the journey work. The answer is yes/no plus the remaining condition that decides.",
    "counterfactual-intervention": "Ask whether the fixed subject could accomplish the goal after one named plausible addition (a ramp, a marked crossing, a curb cut). The answer is yes/no plus what still decides.",
    "spatial-counterfactual": "Displace one visible object qualitatively (flush against the wall, onto the verge) and ask whether a functional relation still holds. The answer is yes/no plus the geometric reason.",
    "vantage": "Ask whether the subject can see a goal-relevant target from their stated position. The answer is yes/no plus the occluder (or the clear line of sight).",
    "false-premise": "Presuppose a usable object NOT in the photo inside a natural plan and ask whether the plan works. The only correct answer states that the premise is false — no such object is visible.",
    "cannot-determine": "Ask about a goal-relevant property this frame genuinely cannot settle. The only correct answer is that the photo cannot settle it, naming the occlusion.",
}

OPENQA_SINGLE_TEMPLATE = """You are writing ONE open-ended exam question (no answer options) for a benchmark that separates vision-language models that truly understand a street scene from models that caption and guess. Item number {item_number}, of type **{type_name}**, in **{mode}** mode, about the provided photo.

## Scene analysis (do this before writing)

List what anyone would plausibly do here — goals target visible destinations or functions, never surfaces or regions. Trace the route an able-bodied adult would take and where it costs effort; consider which hypotheticals would change that route. Subjects are mostly everyday users (a driver, a courier with a loaded trolley, a visitor on foot, someone pushing a stroller, an older adult); use a specific accessibility group as the stem's subject when the deciding condition is one that group meets. Never use personal names. The subject is always fixed in the stem — never ask WHO can or cannot do something.

## Discard freely — we only keep the best

We have millions of photos; this one is expendable. If it is not unmistakably suitable for this item type, write exactly the two words NO ITEM followed by a colon and one short reason of your own, and nothing else.

## The non-negotiables

1. **Unambiguous — the defining requirement of this track.** The question must admit exactly ONE defensible answer at its level of detail. Imagine three careful humans answering from the photo: they must converge. Pin the question tightly — which subject, which start, which destination, which aspect — until the answer space collapses to one. If a second different answer would also be correct, rewrite or discard.
2. **Decidable from this photo alone.** No accessibility standards, no typical-street priors, no exact sizes or distances; claim an absence only when the place where the thing would be is clearly visible and empty; build only on visual evidence you are positive about, preferring the foreground.
3. **Navigation hard rule.** The item is about a navigation from A to B: natural (the most likely real movement), precise (A, every leg, and B pinned to specific visible landmarks), foreground-anchored (start or end near the camera). {mode_rules}
4. **Prior-proof.** A reader without the photo must not be able to answer from world knowledge or phrasing. The most common real-world condition must not be the answer by default.
5. **Immediate.** Simple, sure paths: few legs, every leg through plainly visible ground; never route through unclear, distant, or occluded regions.

## Your item type

{type_guidance}

{slot_extra}

## Output format

Q{item_number} [{type_name}, {mode}]: <the question; GIVEN items include the numbered route in the stem>
Answer: <the single correct answer — one short factual sentence>
Acceptable: <2-3 acceptable phrasings of the same answer, separated by " ; ">
Navigation: <A → intermediate legs → B, each pinned to a specific visible landmark>
Grounding: <2-5 short true/false statements separated by " ; " — the visual facts the item stands on>
Certainty: <integer 0-100 — your honest probability that the answer is uniquely correct and every grounding fact visibly true>
Decidability: <one or two sentences: what in the photo settles the answer, and why no other answer is defensible>
"""


def build_openqa_single_prompts() -> list[str]:
    """One open-ended generation prompt per item slot (same slots as v5s)."""
    mode_rules = {
        "DERIVE": (
            "Hard rule for DERIVE: the stem contains NO numbered steps and never references "
            '"step N"; describe places in words.'
        ),
        "GIVEN": (
            "Hard rule for GIVEN: the stem MUST contain the full numbered route (3-5 steps, "
            "each naming a visible landmark)."
        ),
    }
    return [
        OPENQA_SINGLE_TEMPLATE.format(
            item_number=index + 1,
            type_name=type_name,
            mode=mode,
            mode_rules=mode_rules[mode],
            type_guidance=OPENQA_TYPE_GUIDANCE[type_name],
            slot_extra=extra,
        )
        for index, (type_name, mode, extra) in enumerate(V5_SINGLE_SLOTS)
    ]


OPENQA_AMBIGUITY_JUDGE_PROMPT = """You are judging ONE open-ended question written about the attached street photo. Think the problem through carefully, then return only a final JSON verdict.

Question: {question}
Reference answer: {answer}
Acceptable variants: {acceptable}
Claimed decidability: {decidability}

Judge, in this order:
1. UNAMBIGUOUS — at its level of detail, does the question admit exactly one defensible answer? Imagine three careful humans answering from the photo: would they all converge on the reference answer (allowing wording differences)? If a second, materially different answer is also defensible, this check fails.
2. ANSWERABLE — is the answer decidable from this photo alone: no world priors, no standards, no regions too blurry, distant, or occluded to verify? (Exception: a question whose correct answer is explicitly that the photo cannot settle it passes this check exactly when the property is genuinely unassessable.)
3. CORRECT — is the reference answer actually right for this photo?
4. WELL-POSED — fixed subject, anchored start and destination, a single question (no double-barreled asks), no vague regions ("the area"), no exact measurements, plain language.

Return only the final JSON object — no analysis or prose around it:
{{"pass": true, "ambiguous": false, "failed_checks": [], "reason": "one or two sentences"}}
Set pass to true only if ALL four checks hold; list every failed check name in failed_checks.
"""

RANK_IMAGES_TOURNAMENT_PROMPT = """You are an urban accessibility expert curating street-view photos for a benchmark.

WHY WE ARE ASKING YOU THIS.
The photos you promote will be segmented, numbered, and handed to a question-writing stage that works in fixed steps: it lists the natural DESTINATIONS in the scene (a door, a shop, a stop, a crossing, a platform); picks an everyday single-leg JOURNEY with a precise, compact start near the camera; walks the ordered CHAIN OF SURFACES that journey traverses; characterizes the STATE of each surface (slope, level changes, material, width and clearance, obstructions, detectability); chooses the TRAVELER - wheelchair user, blind person with a white cane, parent pushing a stroller, elderly person with a walker, delivery worker with a trolley, person on crutches, traveler with a suitcase - for whom ONE surface state becomes THE decisive challenge; and finally writes a multiple-choice question whose gold option names exactly that challenge, and whose three distractors are challenges fully plausible for such a street in text but positively ABSENT in the picture.
A photo is valuable exactly insofar as it feeds this machinery with a HARD, DIAGNOSTIC item: a question a model answers correctly only by truly looking at this scene through this traveler's body, and gets wrong if it merely captions the image or recites generic accessibility knowledge. However pretty, a photo that cannot host such an item is worthless here.

You see {n_images} street-view photos, attached after this text in order: the first attached image is Photo 1, the second is Photo 2, and so on up to Photo {n_images}. Rank ALL of them from most to least promising. Rank by comparison, not by absolute scores - which of THESE photos offers the richest situation.

HOW TO JUDGE - mentally dry-run the question pipeline on each photo, and rank by how far it gets and how hard the resulting item would be:

1. DESTINATION TEST. Is there a visible place someone would actually head for - an entrance, a crossing, a stop, a platform, a shop front? No destination means no journey, no traveler, no question: such a photo loses to ANY photo that has one.

2. JOURNEY READABILITY. Is there a precise start spot near the camera that a constrained traveler could genuinely occupy (flat, compact, not mid-stairs, not in the traffic lane), and is the route from start to destination visible essentially END TO END? The surface chain must be checkable: bulletproof options require positively verifying what is present AND what is absent along the route. A route that vanishes behind cars, walls, or the frame edge cannot host bulletproof options and drops.

3. DECISIVE, TRAVELER-DEPENDENT CHALLENGE. Does one surface state on that route block or endanger one traveler while barely touching another - a curb without a cut, a step at a threshold, a knee-height chain, grooves, a squeeze between obstacles? The sharper the contrast between travelers, the more diagnostic the item. A journey a barrier stops ENTIRELY, with no alternative in view, is valuable too: it hosts a why-does-this-fail item.

4. HARDNESS. Prefer the subtle over the screaming. The best challenge is visible on a careful look but easy to miss in a caption: a missing curb cut at an otherwise standard-looking crossing, a low lip in shadow, an obstacle at a height a cane sweep passes under. Scenes where generic priors MISLEAD - where "streets like this usually have X" gives the wrong answer for THIS street - are gold. A photo whose challenge any captioner names instantly hosts an easy item and loses to a subtler rival.

5. DISTRACTOR SOIL. Is this the kind of street where OTHER challenges would be textually plausible yet are verifiably absent here - no tram grooves on this crossing, no bollards at this entry, no parked cars pinching this sidewalk? The richer the family of absent-but-plausible challenges, the more similar and shortcut-proof the four options can be made.

Judge each surface state with the common sense of a seasoned auditor, a grain of salt included: not every feature is a hazard, and a shallow lip need not be perfectly visible - read edges, shadows and curb lines conservatively, and credit a photo only for what the image actually supports.

LOSERS AND PENALTIES.
A plain open road, mostly sky, a blank wall, an empty parking lot, or a scene with no visible destination cannot outrank any photo that shows one. Penalize near-duplicates of a better photo: if two photos show the same situation, the one with more readable detail wins and the other drops. Penalize unreadability only where it genuinely prevents verifying the route.

DISCIPLINE.
- Judge only what is visible. Do not imagine what is around the corner or assume what streets like this usually have.
- Do not favor a photo for beauty, weather, novelty, or image quality except where readability genuinely limits the items.
- Do not favor photos by their position in the list: Photo 1 earns nothing by coming first.

Think briefly and decisively: keep your private reasoning under roughly {thinking_budget} tokens - a quick dry-run of each photo through the five tests, then commit. Do not deliberate photo by photo at length or re-rank repeatedly.

OUTPUT.
Return only the final JSON object - no analysis, no markdown, no prose:

{"ranking": [photo numbers, best first, all {n_images} exactly once], "reason": "one sentence on why the winner won: its destination, its journey, and the subtle decisive challenge it hosts"}
"""



VISUAL_CUE_PROMPT = """/no_think
You are inspecting one street-view image.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"cues":[{{"aspect_id":"...","aspect":"...","metric":"...","cue":"...","accessibility_issue":"...","question_target":"...","grounded":true}}]}}

Choose at most {max_cues} visual cues that are directly visible in the image.
Use these candidate urban aspects:
{aspects}

Each cue must be about one of the listed key metrics for its chosen main domain.
Each cue must report the observed condition of that metric: a general streetscape property an auditor could assess across many different city images, not a one-off detail unique to this photo.
Set metric to the key metric the cue assesses.
Do not build a cue around an exact size, width, height, or distance: such values must be eyeballed, are easily disputed, and can be guessed from typical priors. Prefer presence or absence, what is causing a barrier, the type or configuration of something, or a small count. When the metric is not numeric, name the concrete thing observed (what is causing an obstruction, what a surface is made of) rather than rating it as good/poor or minor/severe.
Do not build a cue around a single transient object (a specific car, van, sign, or pedestrian), its color, or its position in the frame. Describe the durable accessibility condition of the street, sidewalk, crossing, or frontage instead.
Each cue must describe a concrete accessibility barrier, affordance, or usability condition, not just an object, color, material, or label.
Set accessibility_issue to the accessibility consequence visible in the image.
Set question_target to the diagnostic accessibility assessment the later question should test, phrased so the same assessment could apply to other street scenes.
Return an empty cues list if the image lacks a clearly visible, interesting accessibility barrier, affordance, or usability condition.
"""

ONTOLOGY_CUE_VALIDATION_PROMPT = """/no_think
You are validating visual cues from one street-view image against an urban ontology.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"accepted_indices":[0,2]}}

Accept a cue only if all are true:
- The cue describes something directly visible in the image.
- The cue belongs to its stated ontology aspect.
- The cue is specifically about one of the aspect's key metrics.
- The cue is interesting for the aspect's core rationale.
- The cue names a concrete accessibility barrier, affordance, or usability condition.
- The cue is concrete enough to support a visual multiple-choice question.

Ontology summary:
{ontology}

Candidate cue definitions:
{aspect_definitions}

Generated cues:
{cues}
"""

CUE_VISUAL_VALIDATION_PROMPT = """/no_think
You are validating one visual cue against the street-view image it was taken from.
Look directly at the image and check the cue carefully.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"valid":true,"interesting":true,"reason":"..."}}

Set valid to true only if every factual claim in the cue is clearly and unambiguously true in this image:
- Verify it against what is actually visible. If any part is exaggerated, partially true, or about something not actually in the image, set valid to false.
- If the cue states or implies an exact size, width, height, or distance, set valid to false: such values cannot be reliably confirmed by eye and are easily disputed.
- If the claim could be guessed from common priors without looking at this specific image (for example assuming a sidewalk is about 1-2 meters wide, or that a car is red), set valid to false.

Set interesting to true only if the cue describes a meaningful, diagnostic accessibility condition that an auditor would genuinely care about, not a trivial, default, or obvious observation.

Cue:
{cue_item}
"""

ACCESSIBILITY_RELEVANCE_JUDGE_PROMPT = """/no_think
You are judging whether one multiple-choice street-view question is relevant to urban accessibility.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"relevant":true,"accessibility_dimension":"...","reason":"..."}}

A relevant question must satisfy all of these:
- It asks about one of the key metrics for this main domain.
- It is interesting for the core rationale of this main domain.
- It matches the cue's metric, accessibility_issue, and question_target.
- It is a reusable template: it could be asked of many different city street-view images, and it does not name or locate a single specific object (no "the van", "in the foreground", "behind the fence").
- Its answer is objective: a measurement, a count, or a concrete visible fact, not a subjective quality rating such as good/fair/poor or none/minor/moderate/severe.
- To answer it, the model must autonomously detect the relevant visual cue in the image.
- It is not merely generic object/color recognition unless that visual fact is necessary for one of the listed key metrics.
- The options and correct answer are compatible with the key metric and core rationale.

Relevant main-domain context:
{aspect_context}

Question item:
{question_item}
"""

QUESTION_PROMPT = """/no_think
Create one diagnostic accessibility assessment question from this private street-view cue.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"question":"...","choices":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"A","rationale":"..."}}

Cue item:
{cue_item}

Relevant main-domain context:
{aspect_context}

Write a reusable template question with an objective answer:
- The question stem must read naturally for any city street-view image. A reader must not be able to tell which specific photo it was written for. Do not name or locate a specific object or use phrases like "the van", "in the foreground", "on the right", or "behind the fence". Ask about the street, sidewalk, crossing, frontage, or pedestrian path as a whole.
- The answer must be objective and verifiable, not a personal judgment. Do not ask for an exact size, width, height, or distance: such values must be eyeballed, are easily disputed, and can be guessed from typical priors. Prefer a concrete, identifiable fact visible in the scene (what is present, what is causing a barrier, the type or configuration of something) or a small count.
- Do not ask for subjective quality ratings or qualitative ladders. Never frame the question as "how would you describe/rate ...", and never use option sets like good/fair/poor, none/minor/moderate/severe, or low/medium/high. Even if a key metric is defined on such a scale, reframe it into an objective question (for example, ask what is causing an obstruction, what the surface is made of, or how many of something are present).
- The choices may be specific to this picture; only the question stem must stay generic.

Make the four options prior-balanced (this is the most important requirement):
- A reader who CANNOT see the image must have no way to prefer one option. Ignoring the image, all four must look equally likely to be the answer.
- Every option must be a common, realistic condition for this kind of street scene. Include the most typical or expected condition as one of the DISTRACTORS, so the correct answer is never simply "the most common situation in the world".
- Do not let the correct answer be the default that someone would assume without looking (for example assuming a crossing has a ramp, a street has a sidewalk, or a surface is paved). If the image shows the less common condition, make sure the common condition appears as a distractor of equal weight.
- Never include a rare, extreme, climate-impossible, or obviously-eliminable option (for example snow, ice, flooding, or indoor scenes in a temperate city). Such options are discarded for free and unbalance the question.
- Final check: imagine you cannot see the image. If one option still stands out as the most likely answer, rewrite the options until none does.

Rules:
- The cue is private evidence. Do not quote or paraphrase the cue in the question.
- The final question and choices must test whether the model can autonomously detect the relevant condition in the image.
- The final question should feel useful to an accessibility auditor surveying a whole city, not like visual trivia about one object.
- The question should assess one of the key metrics for this main domain, reframed as an objective measurement, count, or concrete fact.
- The question must be interesting for the core rationale of this main domain.
- Do not ask color/material/object-recognition questions unless that attribute is itself one of the listed key metrics.
- Use the cue's metric, accessibility_issue, and question_target to frame a diagnostic accessibility assessment.
- Ask about a visible accessibility barrier, affordance, or usability condition, but do not reveal the observed value in the question.
- All four choices must be the same semantic type and similarly plausible in a street scene.
- All four choices must have similar length and detail.
- Do not make the correct answer more specific, longer, or more natural than the distractors.
- The correct answer must be directly supported by the cue.
- Use exactly four choices: A, B, C, D.
- Avoid subjective wording.
- The answer must be one of A, B, C, D.
"""

DIRECT_QUESTION_PROMPT = """/no_think
You are an urban accessibility auditor inspecting one street-view image.
Create up to {max_questions} multiple-choice questions, each testing a different accessibility property that is directly visible in this image.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"questions":[{{"aspect_id":"...","aspect":"...","metric":"...","question":"...","choices":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"A","rationale":"..."}}]}}

Choose accessibility aspects from this list:
{aspects}

Rules for every question:
- Base it only on something directly visible in this image, and set aspect_id to the chosen aspect. The correct answer must be supported by the image.
- The question stem must be a reusable template: it must read naturally for any city street-view image, and a reader must not be able to tell which specific photo it was written for.
- Do not name or locate a specific object, and do not use spatial qualifiers such as "the van", "in the foreground", "on the left", "on the right", or "behind the fence". Ask about the street, sidewalk, crossing, frontage, or pedestrian path as a whole.
- The answer must be objective and verifiable, not a personal judgment. Prefer a quantitative answer (a measurement, a band, or a count) whenever the property is measurable. When it is not naturally numeric, make the choices concrete, identifiable facts visible in the scene.
- Do not ask for subjective quality ratings or qualitative ladders. Never frame the question as "how would you describe/rate ...", and never use option sets like good/fair/poor, none/minor/moderate/severe, or low/medium/high.
- The choices may be specific to this picture, but the question stem must stay generic.
- Do not ask color/material/object-recognition questions unless that attribute is one of the listed key metrics.
- Use exactly four choices A, B, C, D, all the same semantic type and similarly plausible in a street scene.
- All four choices must have similar length and detail. Do not make the correct answer longer, more specific, or more natural than the distractors.
- Avoid absurd distractors such as snow, underwater, or indoors unless the image supports them.
- Each question must target a different accessibility aspect or metric.
- The answer must be one of A, B, C, D.
Return an empty questions list if the image lacks any clearly visible accessibility barrier, affordance, or usability condition.
"""

COUNTERFACTUAL_SET_PROMPT = """/no_think
You are an urban accessibility auditor. Build a counterfactual multiple-choice exam from ONE street-view image.
The exam must test whether a model has a causal model of the scene, not just object detection.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"items":[{{"type":"perception","question":"...","choices":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"A","premise_valid":true,"distractor_failure_modes":{{"B":"...","C":"...","D":"..."}},"rationale":"..."}}]}}

Produce EXACTLY 8 items, in this order, with these exact type values:
1. type="perception"       - detect one element actually visible.
2. type="perception"       - detect a different visible element.
3. type="chained"          - require combining at least two visible facts into one conclusion.
4. type="chained"          - a different two-fact inference.
5. type="counterfactual"   - necessity vs sufficiency: "if <one barrier> were removed or changed, would access improve?"; the correct answer must account for the OTHER barriers that still remain.
6. type="counterfactual"   - causal dependency: map an intervention to the SPECIFIC user group it does or does not help.
7. type="false_premise"    - the question presupposes something that is NOT present in the image; the correct option states that the premise is false / that thing is not visible. Set premise_valid to false for this item only.
8. type="cannot_determine" - ask about something genuinely not visible in this image; the correct option is that it cannot be determined.

These barriers have already been verified as truly present in this image. Build the exam ONLY on facts you can confirm by looking; use these as the barrier inventory:
{barriers}

Rules for every item:
- The correct answer must be decidable by a human looking only at this image. If you are not certain it is decidable, replace the item with one that is.
- Exactly four options A, B, C, D; exactly one correct; set "answer" to the correct letter.
- Each of the three distractors must encode a SPECIFIC reasoning failure, named in distractor_failure_modes (for example: "treats the removed barrier as the only one", "invents a detail not in the image", "gets the geometry or causal direction wrong", "accepts a false premise", "overclaims beyond what is visible").
- Counterfactual items must hinge on barriers being INDEPENDENT (removing one does not remove the others), or on an intervention helping only specific users. The salient/obvious obstacle must NOT be the full answer. For the causal-dependency item, prefer asking which user group STILL faces a barrier after an intervention, not which group obviously benefits.
- Every option, including distractors, must be a realistic condition that genuinely occurs on an ordinary city street. NEVER use snow, ice, flooding, standing water, swimming, animals, cranes, or any element absent from the scene as a distractor. Each distractor must be a plausible real alternative that a reader could not rule out without seeing the image.
- All four options must be the same type, similar length and detail, and prior-balanced: a reader who cannot see the image must have no way to prefer one. Never make the correct option longer or more specific than the distractors.
- No exact sizes, widths, or distances. No subjective ladders (good/fair/poor, none/minor/moderate/severe, low/medium/high).
- For the false_premise item: do NOT phrase it as "is there an X?". Instead presuppose the nonexistent feature inside the question as if it were present, and ask about using or modifying it (for example, "If the existing curb ramp were widened, would step-free access improve?" when no ramp exists). The correct option states the premise is false because that feature is not present; the three distractors must each reason as if the feature existed.
- For the cannot_determine item: ask about a property that is genuinely occluded or out of frame (for example the surface beyond a gate, the condition around the next corner, or whether a feature exists outside the visible area). Do NOT ask for a size or measurement. The three distractors must be confident, specific claims about that hidden property, so "cannot be determined" is not an obviously safe guess.
- Across the 8 items, cover different barriers and elements from the inventory; do not keep testing the same one or two barriers.
- Set premise_valid to false only for the false_premise item; true for all others.
"""

COUNTERFACTUAL_SET_DIRECT_PROMPT = """/no_think
You are an urban accessibility auditor. Build a counterfactual multiple-choice exam from ONE street-view image.
The exam must test whether a model has a causal model of the scene, not just object detection.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"items":[{{"type":"perception","question":"...","choices":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"A","premise_valid":true,"distractor_failure_modes":{{"B":"...","C":"...","D":"..."}},"rationale":"..."}}]}}

Produce EXACTLY 8 items, in this order, with these exact type values:
1. type="perception"       - detect one element actually visible.
2. type="perception"       - detect a different visible element.
3. type="chained"          - require combining at least two visible facts into one conclusion.
4. type="chained"          - a different two-fact inference.
5. type="counterfactual"   - necessity vs sufficiency: "if <one barrier> were removed or changed, would access improve?"; the correct answer must account for the OTHER barriers that still remain.
6. type="counterfactual"   - causal dependency: map an intervention to the SPECIFIC user group it does or does not help.
7. type="false_premise"    - the question presupposes something that is NOT present in the image; the correct option states that the premise is false / that thing is not visible. Set premise_valid to false for this item only.
8. type="cannot_determine" - ask about something genuinely not visible in this image; the correct option is that it cannot be determined.

Before writing any item, look carefully and identify for yourself every accessibility-relevant condition you can clearly see in this image (sidewalk presence and surface, curb ramps or their absence, obstructions in the pedestrian path, crossings, building frontage, steps or level changes, surface hazards, and how these elements relate spatially). Build the exam ONLY on conditions you can directly confirm by looking; do not write any item whose answer you cannot verify from the image. Make full use of the scene's detail rather than a small summary.

Rules for every item:
- The correct answer must be decidable by a human looking only at this image. If you are not certain it is decidable, replace the item with one that is.
- Exactly four options A, B, C, D; exactly one correct; set "answer" to the correct letter.
- Each of the three distractors must encode a SPECIFIC reasoning failure, named in distractor_failure_modes (for example: "treats the removed barrier as the only one", "invents a detail not in the image", "gets the geometry or causal direction wrong", "accepts a false premise", "overclaims beyond what is visible").
- Counterfactual items must hinge on barriers being INDEPENDENT (removing one does not remove the others), or on an intervention helping only specific users. The salient/obvious obstacle must NOT be the full answer. For the causal-dependency item, prefer asking which user group STILL faces a barrier after an intervention, not which group obviously benefits.
- Every option, including distractors, must be a realistic condition that genuinely occurs on an ordinary city street. NEVER use snow, ice, flooding, standing water, swimming, animals, cranes, or any element absent from the scene as a distractor. Each distractor must be a plausible real alternative that a reader could not rule out without seeing the image.
- All four options must be the same type, similar length and detail, and prior-balanced: a reader who cannot see the image must have no way to prefer one. Never make the correct option longer or more specific than the distractors.
- No exact sizes, widths, or distances. No subjective ladders (good/fair/poor, none/minor/moderate/severe, low/medium/high).
- For the false_premise item: do NOT phrase it as "is there an X?". Instead presuppose the nonexistent feature inside the question as if it were present, and ask about using or modifying it (for example, "If the existing curb ramp were widened, would step-free access improve?" when no ramp exists). The correct option states the premise is false because that feature is not present; the three distractors must each reason as if the feature existed.
- For the cannot_determine item: ask about a property that is genuinely occluded or out of frame (for example the surface beyond a gate, the condition around the next corner, or whether a feature exists outside the visible area). Do NOT ask for a size or measurement. The three distractors must be confident, specific claims about that hidden property, so "cannot be determined" is not an obviously safe guess.
- Across the 8 items, cover different accessibility conditions visible in the scene; do not keep testing the same one or two.
- Set premise_valid to false only for the false_premise item; true for all others.
"""

COUNTERFACTUAL_ITEM_JUDGE_PROMPT = """/no_think
You are verifying ONE multiple-choice item against the street-view image it was written for.
Look directly at the image and check the item carefully.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"valid": true, "reason": "..."}}

The field "answer" gives the option the item claims is correct. Set valid to true only if ALL of these hold:
- The claimed correct option is actually correct and is decidable from this image alone.
- Every other option is actually incorrect for this image; there is no second defensible answer.
- The item does not depend on an exact size, width, or distance, and is not a subjective quality rating.
- If item type is "false_premise": exactly one option must state that the premise is false / the feature is absent, that option must be the claimed correct one, and the presupposed feature must genuinely NOT be present in the image.
- If item type is "cannot_determine": the asked property must genuinely be not visible or not determinable from this image, and the "cannot be determined" option must be the claimed correct one.
If any condition fails, set valid to false and give the single most important reason.

Item type: {item_type}
Item:
{item}
"""

BARRIER_GRAPH_PROMPT = """/no_think
You are an urban accessibility auditor. Extract a typed scene graph from ONE street-view image.
Report only what you can directly confirm by looking. The graph will be fact-checked claim by claim; an unsupported claim wastes the whole image.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"paths":[{{"id":"p1","from":"...","to":"...","segments":["s1","s2"]}}],
 "barriers":[{{"id":"b1","element":"...","on_segments":["s1"],"blocks_groups":["wheelchair"],"mitigated_by":["relocate_object"]}}],
 "absent_features":["..."],
 "occluded":["..."],
 "spatial_order":[["b1","before","b2","along","p1"]]}}

These accessibility conditions have already been verified as present in this image; use them to seed the barrier list, then add any further barriers you can directly confirm:
{barriers}

Rules:
- paths: pedestrian routes a person would actually take in this scene (street to entrance, along the sidewalk, across the road). Split each into segments at points where conditions change.
- barriers: durable conditions that impede use of a segment. For each: element (concrete thing or condition, no exact sizes), on_segments (every segment it affects), blocks_groups (subset of: wheelchair, blind, low_vision, elderly, stroller - only groups genuinely impeded), mitigated_by (subset of: relocate_object, repave, add_ramp, add_tactile_paving, add_handrail, widen_path, add_crossing, remove_step). Do not list transient objects (a parked car, a pedestrian) as barriers.
- absent_features: features an auditor would expect on a street like this that are clearly NOT present (for example curb_ramp, tactile_paving, handrail, marked_crossing, continuous_sidewalk). Only list a feature as absent if its absence is visually clear, not merely out of frame.
- occluded: scene regions that are genuinely not assessable from this frame (behind a gate or wall, around a corner, beyond the visible street end). Name the region and what about it cannot be assessed.
- spatial_order: before/after relations of barriers along a path, only where the order is visually unambiguous.
- Every id must be unique. Every on_segments entry must reference a declared segment. Report nothing you are not certain of: omission is safe, invention is not.
"""

GRAPH_FACT_JUDGE_PROMPT = """/no_think
You are verifying ONE atomic claim about a street-view image. Look directly at the image.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"verified":true,"reason":"..."}}

Set verified to true only if the claim is clearly and unambiguously true in this image:
- A claim that something is PRESENT or lies on a path must be directly visible.
- A claim that something is ABSENT must be checkable: the place where it would be is visible and it is not there. If that place is occluded or out of frame, set verified to false.
- A claim that a region is OCCLUDED / not assessable is verified only if that region genuinely cannot be evaluated from this frame.
- A claim about spatial ORDER along a path is verified only if the order is visually unambiguous.
- A claim that a barrier blocks a specific user group is verified only if the visible configuration would genuinely impede that group.
- If the claim is exaggerated, partially true, or requires guessing a size or anything not eyeball-checkable, set verified to false.

Claim type: {fact_type}
Claim:
{fact}
"""

VERBALIZE_COUNTERFACTUAL_PROMPT = """/no_think
You are rendering ONE multiple-choice item from a machine-built specification. You are a writer, not a reasoner: the correct answer and the meaning of every option are FIXED.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"question":"...","choices":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"{gold_letter}","rationale":"..."}}

Specification (gold and distractor meanings are final):
{candidate}

Verified scene facts you may reference (and nothing else):
{source_facts}

Rules:
- Express the question_skeleton as a fluent stem and each option skeleton as a fluent option. Do NOT change which option is correct, do NOT alter what any option asserts, do NOT introduce any fact outside the verified facts above.
- Keep the gold at letter {gold_letter}; downstream permutation handles position.
- The stem must read naturally for a city street-view image; avoid naming frame positions ("on the left", "in the foreground") unless the skeleton is explicitly spatial.
- No exact sizes, widths, or distances. No subjective ladders (good/fair/poor, none/minor/moderate/severe, low/medium/high).
- All four options must be the same semantic type, similar length and detail, and prior-balanced: never make the correct option longer, more specific, or more natural than the distractors.
- For abstention or premise-denial options, use natural phrasing ("It cannot be determined from this image", "No such feature is present in this scene") whether the option is correct or not.
"""

ABSTENTION_DISTRACTOR_PROMPT = """/no_think
You are editing ONE multiple-choice street-view item. The item's premise is valid and its gold answer is decidable from the image.
Your task: rewrite exactly ONE of the WRONG options into a denial or abstention option, so that such options also appear in items where they are incorrect.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"replace_letter":"B","new_option":"...","reason":"..."}}

Rules:
- Pick replace_letter among the wrong options only; NEVER replace the option marked as the gold answer ({answer}).
- new_option must be a denial or abstention statement that fits the question stem naturally, chosen from these patterns: "It cannot be determined from this image", "No such feature is present in this scene", "The premise of the question does not hold here". Adapt the wording to the stem so it reads naturally; keep length and tone similar to the remaining options.
- The new option must be genuinely WRONG for this image: the asked property IS determinable and the gold answer IS correct. If the item seems borderline undeterminable, return replace_letter as an empty string instead of editing.
- Do not change the stem, the other options, or the gold answer.

Item:
{question_item}
"""

DECOMPOSED_OPTION_JUDGE_PROMPT = """/no_think
You are verifying ONE multiple-choice item against the street-view image it was written for.
Judge EACH option independently. Look directly at the image for every option.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"options":{{"A":"true","B":"false","C":"undeterminable","D":"false"}},"premise_present":true,"asked_property_visible":true,"reason":"..."}}

For each option letter, output exactly one of:
- "true"            - the statement is clearly and unambiguously correct for this image.
- "false"           - the statement is clearly incorrect for this image.
- "undeterminable"  - the image alone cannot settle whether the statement is correct (occluded, out of frame, or requires a measurement that cannot be eyeballed).

Also set:
- premise_present: whether every feature the question stem presupposes is actually visible in the image (false if the stem assumes something absent, e.g. "the existing curb ramp" when none exists).
- asked_property_visible: whether the property the question asks about is itself visible/decidable in this image.

Judge strictly:
- Do not give an option "true" because it is the most typical condition in the world; verify it in THIS image.
- An option that is partially true or exaggerated is "false".
- If an option states or implies an exact size, width, or distance, it is "undeterminable".
- Do NOT use the item's own answer key or rationale; they are not shown to you. Judge only from the stem, the options, and the image.

Item type: {item_type}
Question: {question}
Options:
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
"""

ANSWER_PROMPT = """/no_think
Answer the question. Reply with only one letter: A, B, C, or D.

Question: {question}
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
"""

OPTION_ONLY_ANSWER_PROMPT = """/no_think
You are guessing the most plausible answer for an urban street-view multiple-choice item.
You do not see the image or the question. Use only the answer options.
Reply with only one letter: A, B, C, or D.

A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
"""


RANK_QUESTIONS_TOURNAMENT_PROMPT = """You are ranking finished exam items for a street-scene benchmark that separates vision-language models with genuine causal scene understanding from models that caption and guess. Every item shown to you has ALREADY survived four adversarial gates (blind reader, options-only, blurred photo, pattern matcher) — your job is the last selection: among gate-proven items, which are the BEST benchmark questions.

You see {n_items} items. Their photos are attached after this text in order: the first attached image belongs to Item 1, the second to Item 2, and so on up to Item {n_items}. Each item's question card (stem, options, keyed answer, type) is printed below. Rank ALL items from best to worst.

## What makes an item win

Rank by comparison, not absolute scores — which of THESE items is the strongest exam material:

1. **The photo decides it.** Looking at the photo, the keyed answer is clearly and uniquely right, and every distractor is clearly wrong — no second defensible reading, no reliance on what might be outside the frame (except for explicit cannot-determine items, where the occlusion must be real).
2. **Reasoning depth.** Items that force combining several visible conditions, tracing a route, or reasoning about an intervention beat single-glance perception checks of similar quality.
3. **Clean craft.** Natural, concrete stem; options of the same kind and similar length; nothing that telegraphs the answer to a careful reader; no trivia, no exact sizes, no subjective severity ladders.
4. **Scene fit.** The question engages what is genuinely distinctive in its photo. An item that could be pasted onto any street photo loses to one anchored in this scene's specific configuration.

Penalize: ambiguous or crowded stems, interchangeable-sounding options where the gold is only debatably better, items whose difficulty comes from unclear wording rather than the scene, and near-duplicate items on the same photo (the sharper one wins).

## Discipline

- Judge each item against its OWN photo (Item k -> attached photo k). Never mix photos up.
- Do not favor items by list position or by question type fashion: a superb perception item beats a sloppy counterfactual.

Think briefly and decisively: keep your private reasoning under roughly {thinking_budget} tokens — check each item against its photo once, then commit.

## Output

Return only the final JSON object — no analysis, no markdown, no prose:
{{"ranking": [2, 1, 3, 4]}}

"ranking" lists the item numbers from best to worst and must contain every number from 1 to {n_items} exactly once.

## Items

{item_cards}
"""
