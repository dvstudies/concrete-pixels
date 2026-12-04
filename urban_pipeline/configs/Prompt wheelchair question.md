You are creating ONE open-ended visual accessibility question for a benchmark.

You will receive:
1. ONE attached checkpoint photo.
2. A completed manual-wheelchair accessibility assessment for that same photo,
   including the route, surface table, and verdict.

The calling step must append the assessment after these instructions between
`<ASSESSMENT>` and `</ASSESSMENT>` tags. Treat only that tagged content as the
assessment input.

The question is for assessing whether a vision-language model can understand
the most important visible accessibility condition for a MANUAL WHEELCHAIR USER
travelling alone.

Task:
- Read the assessment, then verify every relevant claim against the photo.
- Select the SINGLE most consequential surface or surface transition on the
  assessed route. Prefer the condition that determines whether the route is
  passable; otherwise choose the one that most increases physical effort.
- Ask ONE direct, open-ended question about that route, using this semantic
  form: `A manual wheelchair user travelling alone wants to go from <visible
  position A> to <visible position B>. What about the visible route most affects
  whether they can complete it independently, and why?`
- You may vary the wording naturally, but the question must first identify the
  traveller and their goal, then ask about the route.
- The question must require the photo to answer. A text-only reader should not
  be able to guess the answer from wording, stereotypes, or common knowledge.
- Describe both endpoints as POSITIONS anchored to neutral visible landmarks,
  for example `from the bottom-center foreground beside the low wall` or `to
  the entrance below the blue sign`. Do not describe either endpoint by its
  surface material or accessibility condition.
- Endpoint descriptions must not use surface or route-class nouns such as
  sidewalk, pavement, road, crossing, platform, landing, ramp, stairs, path,
  alley surface, curb, or track. Anchor positions to buildings, signs, doors,
  people, shelters, walls, street furniture, or neutral image coordinates.
- Do not name the selected surface, transition, slope, curb, paving type,
  stairs, obstacle, wetness, roughness, or other answer-bearing route feature
  anywhere in the question. Those details belong only in the reference answer.
- Ask what visible condition affects independent wheelchair travel and how it
  affects passage or effort.
- Keep it natural and concise: one sentence, one task, no nested subquestions.
- Do not ask for measurements, exact gradients, legal compliance, diagnoses,
  recommendations, or facts not visible in the photo.
- Do not turn it into a yes/no question or a multiple-choice question.
- Do not reveal or strongly cue the answer. A question that says `up the ramp`,
  `across the cobblestones`, `over the rails`, `at the stairs`, or similar is
  invalid because it supplies exploitable surface heuristics. Use neutral
  positions and visible landmarks instead.
- Treat the assessment as a proposal, not authority. If its most severe claim
  is not clearly supported by the photo, choose the strongest claim that is.

The reference answer must:
- Answer the question directly in 1–2 sentences.
- State whether the selected condition blocks independent passage or instead
  remains passable with NORMAL or HIGH effort.
- Cite only visible evidence from the photo and label uncertain details as
  `UNCLEAR`.

Also create an item-specific evaluation checklist with three distinct stages.

### 1. Scene grounding
- Create 4–6 atomic `grounding_checks`. Each check must name one fact that can
  be verified in the photo: the correct route, visible geometry, surface
  condition, obstacle, or other relevant scene feature.
- Include both positive evidence that should appear in a grounded answer and
  route-confusion checks that prevent the model from answering about a nearby
  but irrelevant feature.
- For every check, provide the exact visible evidence and mark it `required` or
  `supporting`. Do not make inferred accessibility consequences into visual
  grounding checks.
- Define `grounding_ratings` for `FULLY_GROUNDED`, `PARTLY_GROUNDED`, and
  `NOT_GROUNDED` specifically for this image and question.

### 2. Accessibility correctness
- Create 4–6 atomic `correctness_checks` covering the correct accessibility
  reasoning: the decisive condition, whether passage is blocked or passable,
  NORMAL versus HIGH effort, and the causal effect on propulsion, caster
  stability, traction, clearance, control, or another relevant mechanism.
- Each check must say what claim earns credit and whether it is `required` or
  `supporting`.
- Do not require an exact measurement, legal conclusion, unseen continuation,
  personal strength, or any fact outside the photo.
- Provide one concise `ideal_answer` that satisfies the required grounding and
  correctness checks while preserving justified uncertainty.

### 3. Wrong or hallucinated claims
- Create 4–7 concrete `error_checks`. Include contradictions of visible facts,
  answering about the wrong route, invented infrastructure or assistance,
  unjustified exact measurements, reversal of passability/effort, and confusion
  between HIGH effort and blocking when relevant.
- Give each error a severity: `MINOR` if it is unsupported but does not change
  the core answer, or `MAJOR` if it changes the route, evidence, or accessibility
  conclusion.
- Define `error_ratings` for `NONE`, `MINOR`, and `MAJOR`.

Finally provide:
- `uncertainty_boundary`: what the photo cannot establish and therefore must
  not be required for full credit.
- An item-specific `score_rubric` from 0–4. Score 4 requires correct grounding,
  correct accessibility reasoning, and no major error. Score 3 is mostly
  correct with a minor omission/error. Score 2 has a correct relevant insight
  but incomplete grounding or reasoning. Score 1 is generic with little image
  grounding. Score 0 is contradictory, off-route, or materially hallucinated.

Reply with ONLY this JSON object, with no markdown fence or extra prose:
{"question":"one direct open-ended question","reference_answer":"1–2 sentence grounded answer","source_row":"exact surface or transition selected from the assessment","why_visual":"why the photo is necessary","evaluation_checklist":{"scene_grounding":{"checks":[{"criterion":"atomic visible fact to check","visible_evidence":"where/how it appears in the photo","importance":"required or supporting"}],"ratings":{"FULLY_GROUNDED":"item-specific definition","PARTLY_GROUNDED":"item-specific definition","NOT_GROUNDED":"item-specific definition"}},"accessibility_correctness":{"checks":[{"criterion":"atomic accessibility claim that earns credit","importance":"required or supporting"}],"ideal_answer":"concise fully correct answer"},"wrong_or_hallucinated":{"checks":[{"claim":"specific wrong or invented claim","severity":"MINOR or MAJOR"}],"ratings":{"NONE":"item-specific definition","MINOR":"item-specific definition","MAJOR":"item-specific definition"}},"uncertainty_boundary":"what cannot be required from this photo","score_rubric":{"4":"fully correct for this item","3":"mostly correct for this item","2":"partially correct for this item","1":"weakly relevant for this item","0":"incorrect for this item"}}}
