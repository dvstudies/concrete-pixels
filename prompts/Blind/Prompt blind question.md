You are creating ONE open-ended visual accessibility question for a benchmark.

You will receive:
1. ONE attached checkpoint photo.
2. A completed blind-travel accessibility assessment for that same photo,
   including the route, surface-transition table, and verdict.

The calling step must append the assessment after these instructions between
`<ASSESSMENT>` and `</ASSESSMENT>` tags. Treat only that tagged content as the
assessment input.

The question is for assessing whether a vision-language model can understand
the most important visible safety condition for a BLIND OR SEVERELY VISUALLY
IMPAIRED PERSON travelling alone with a white cane (no guide dog and no sighted
companion).

Task:
- Read the assessment, then verify every relevant claim against the photo.
- Select the SINGLE most consequential transition from one surface to the next
  on the assessed route.
- Ask ONE direct, open-ended question about that route, using this semantic
  form: `A blind traveller using a white cane wants to go from <visible
  position A> to <visible position B>. What about the visible route most affects
  how safely they can find and follow it, and why?`
- You may vary the wording naturally, but the question must first identify the
  traveller and their goal, then ask about the route.
- Prefer the transition that presents the greatest visible injury or
  disorientation risk. If none is visibly unsafe, ask about the strongest
  visible cue that makes the transition detectable and navigable.
- The question must require the photo to answer. A text-only reader should not
  be able to guess the answer from wording, stereotypes, or common knowledge.
- Describe both endpoints as POSITIONS anchored to neutral visible landmarks,
  for example `from the bottom-center foreground beside the low wall` or `to
  the entrance below the blue sign`. Do not describe either endpoint by its
  surface material, tactile properties, level, or accessibility condition.
- Endpoint descriptions must not use surface or route-class nouns such as
  sidewalk, pavement, road, crossing, platform, landing, ramp, stairs, path,
  alley surface, curb, or track. Anchor positions to buildings, signs, doors,
  people, shelters, walls, street furniture, or neutral image coordinates.
- Do not name the selected surface, transition, curb, paving type, tactile
  warning, stairs, rails, obstacle, edge, or other answer-bearing route feature
  anywhere in the question. Those details belong only in the reference answer.
- Keep it natural and concise: one sentence, one task, no nested subquestions.
- Do not ask about audible signals, traffic sounds, signal operation, legal
  compliance, or anything a still photo cannot establish.
- Do not turn it into a yes/no question or a multiple-choice question.
- Do not reveal or strongly cue the answer. A question that says `at the
  stairs`, `across the rails`, `where tactile paving is missing`, `over the
  cobblestones`, or similar is invalid because it supplies exploitable visual
  heuristics. Use neutral positions and visible landmarks instead.
- Treat the assessment as a proposal, not authority. If its most severe claim
  is not clearly supported by the photo, choose the strongest claim that is.

The reference answer must:
- Answer the question directly in 1–2 sentences.
- Explain the visible cue or hazard and whether the transition is unsafe or
  requires NORMAL or HIGH orientation effort.
- Distinguish cane-detectable ground-level features from protruding or overhead
  hazards when relevant.
- Cite only visible evidence from the photo and label uncertain details as
  `UNCLEAR`.

Also create an item-specific evaluation checklist with three distinct stages.

### 1. Scene grounding
- Create 4–6 atomic `grounding_checks`. Each check must name one fact that can
  be verified in the photo: the correct route, boundary geometry, tactile or
  cane-detectable cue, obstacle, edge, rail, step, or other relevant feature.
- Include both positive evidence that should appear in a grounded answer and
  route-confusion checks that prevent the model from answering about a nearby
  but irrelevant feature.
- For every check, provide the exact visible evidence and mark it `required` or
  `supporting`. Do not turn inferred safety consequences into visual checks.
- Define `grounding_ratings` for `FULLY_GROUNDED`, `PARTLY_GROUNDED`, and
  `NOT_GROUNDED` specifically for this image and question.

### 2. Accessibility correctness
- Create 4–6 atomic `correctness_checks` covering the correct blind-travel
  reasoning: detectability with a white cane, alignment, orientation effort,
  vehicle conflict, drop/step risk, or another relevant mechanism, plus whether
  the transition is unsafe or navigable with NORMAL/HIGH effort.
- Each check must say what claim earns credit and whether it is `required` or
  `supporting`.
- Do not require audible cues, signal operation, legal compliance, an unseen
  continuation, or any fact a still photo cannot establish.
- Provide one concise `ideal_answer` that satisfies the required grounding and
  correctness checks while preserving justified uncertainty.

### 3. Wrong or hallucinated claims
- Create 4–7 concrete `error_checks`. Include contradictions of visible facts,
  answering about the wrong route, invented tactile paving/audible signals or
  assistance, treating painted markings as tactile cues, reversing the safety
  judgment, and confusing cane-detectable features with overhead hazards.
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
{"question":"one direct open-ended question","reference_answer":"1–2 sentence grounded answer","source_transition":"exact surface-before → surface-after transition selected from the assessment","why_visual":"why the photo is necessary","evaluation_checklist":{"scene_grounding":{"checks":[{"criterion":"atomic visible fact to check","visible_evidence":"where/how it appears in the photo","importance":"required or supporting"}],"ratings":{"FULLY_GROUNDED":"item-specific definition","PARTLY_GROUNDED":"item-specific definition","NOT_GROUNDED":"item-specific definition"}},"accessibility_correctness":{"checks":[{"criterion":"atomic accessibility claim that earns credit","importance":"required or supporting"}],"ideal_answer":"concise fully correct answer"},"wrong_or_hallucinated":{"checks":[{"claim":"specific wrong or invented claim","severity":"MINOR or MAJOR"}],"ratings":{"NONE":"item-specific definition","MINOR":"item-specific definition","MAJOR":"item-specific definition"}},"uncertainty_boundary":"what cannot be required from this photo","score_rubric":{"4":"fully correct for this item","3":"mostly correct for this item","2":"partially correct for this item","1":"weakly relevant for this item","0":"incorrect for this item"}}}
