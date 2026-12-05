"""v4 prompts (goal-rooted, gate-judged). See docs/PIPELINE_v4.md appendix.

Python str.format templates: {{ }} are escaped literal braces (JSON schema shown
to the model); {name} are runtime fill-ins. Every prompt returns JSON only,
except the bare-letter answerers (G2/G3/G5b).
"""

# S0 — tournament curation (tiny VLM, N images + 1 anchor attached)
TOURNAMENT_CURATION_PROMPT = """/no_think
You see {n_images} street-view photos, labeled 1..{n_images}.
Pick the ONE photo that would support the most interesting accessibility questions: a scene where at least one concrete destination is visible (a building entrance, a crossing, a bus stop, a bench, a gate) and where reaching or using it looks clearly different for different people (walking, wheelchair, blind, stroller).

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"winner": 1}}

Rules:
- Judge only by comparison: which photo, among these, offers the richest such situation.
- A plain open road, mostly sky, a blank wall, or a scene with no visible destination cannot win if any alternative shows a destination.
- If several qualify, prefer the photo where different users would clearly face different difficulties on the way to the same destination.
"""

# S1 — destination detection (per catalog entry, image attached)
DESTINATION_DETECTION_PROMPT = """/no_think
Look at this street-view photo and answer ONE closed detection question.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"answer":"yes","region":"...","note":"..."}}

Destination type: {destination_type}
Operational definition: {operational_definition}

Question: is at least one {destination_type}, as defined above, directly visible in this photo?
- "yes"         - clearly visible; set region to where it is (coarse: left/center/right + near/far) and note to what it is.
- "no"          - the place where it would be is visible and it is not there.
- "cannot_tell" - the relevant area is occluded, out of frame, or too unclear to decide.

Rules:
- Apply the definition literally. Do not stretch it to make the photo interesting.
- Do not infer from context (a bus lane does not imply a visible bus stop).
- "cannot_tell" is a fully acceptable answer.
"""

# S1b — crop escalation (zoomed crop attached)
CROP_ESCALATION_PROMPT = """/no_think
You see a ZOOMED CROP of a street-view photo, centered on a region where a detection was claimed.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"confirmed":true,"note":"..."}}

Claim: {claim}

Set confirmed to true only if the claim is clearly and unambiguously true in this crop. If the claimed thing is not visible here, or what is visible does not match the claim, set confirmed to false.
"""

# S3 — goals x groups table cell (per goal x group, image attached)
TABLE_CELL_PROMPT = """/no_think
Look at this street-view photo. Answer for ONE goal and ONE user group only.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"outcome":"blocked","blocking_conditions":["..."],"route":"...","note":"..."}}

Goal: {goal}   (destination: {destination}, located {region})
User group: {group}   ({group_definition})

Question: starting from the most natural point in this scene, can this user accomplish this goal?
- outcome "achievable"    - a usable route exists for this user; blocking_conditions must be [].
- outcome "blocked"       - list in blocking_conditions every visible condition that stops THIS user on THIS route (short concrete phrases naming what and where; no exact sizes).
- outcome "cannot_tell"   - a decisive part of the route is occluded or out of frame; say which part in note.

Rules:
- Judge the whole route as it is actually visible in the photo, not segment by segment from a checklist.
- A condition belongs in blocking_conditions only if it stops THIS group: a step blocks a wheelchair, not a sighted walker; missing tactile guidance affects a blind user, not a stroller.
- Do not invent conditions to make the cell interesting; an empty street is achievable.
- No exact sizes, widths, or distances. No severity ratings.
"""

# S3b — cell verification gate (second family, image attached; binary, no-go)
CELL_VERIFICATION_GATE = """/no_think
You are checking ONE claim about ONE user and ONE goal against this street-view photo. You can only confirm or reject; you cannot edit the claim.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"pass":true,"reason":"..."}}

Goal: {goal}
User group: {group}   ({group_definition})
Claim: {cell}

Set pass to true only if ALL hold, judged directly from the photo:
- The stated outcome is correct for this user and this goal.
- Every listed blocking condition is really visible and really stops this user.
- No clearly visible condition that stops this user is missing from the list.
- If the outcome is "cannot_tell", the named part of the route is genuinely not assessable from this photo.
"""

# S5 — render (strongest writer, image attached)
RENDER_PROMPT = """/no_think
You are rendering ONE multiple-choice item from a machine-built specification, as a short realistic scenario. You are a writer, not a reasoner: the correct answer and the meaning of every option are FIXED.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"question":"...","choices":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"{gold_letter}","rationale":"..."}}

Specification (gold and option meanings are final):
{candidate}

Scenario persona: {persona}   (e.g. "Maria, who uses a wheelchair")
Goal to embed in the stem: {goal}

Rules:
- Open the stem with the persona and the goal ("{persona} wants to ..."), then ask the specified question about it.
- Express each option skeleton as a fluent option. Do NOT change which option is correct, do NOT alter what any option asserts, do NOT add facts beyond the specification and what is visible in the photo.
- Keep the gold at letter {gold_letter}; downstream permutation handles position.
- No exact sizes, widths, or distances. No severity ladders (good/fair/poor, minor/severe, low/medium/high).
- All four options: same semantic type, similar length and detail (length ratio between longest and shortest <= 1.3), prior-balanced - a reader without the photo must have no way to prefer one.
- Abstention or premise-denial options use natural phrasing ("It cannot be determined from this photo", "No such feature is present") whether correct or not.
"""

# S5b — render rank (image + same item in N phrasings + 1 anchor)
RENDER_RANK_PROMPT = """/no_think
You see one street-view photo and {n_versions} phrasings of the SAME multiple-choice item (same correct answer, same option meanings), labeled 1..{n_versions}.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"winner": 1}}

Pick the phrasing that reads most naturally as a realistic scenario, keeps all four options balanced in tone and length, and gives away nothing about which option is correct to someone who cannot see the photo.

Phrasings:
{versions}
"""

# G1 — gold-in-image gate (both families, image attached; binary, no-go)
GOLD_IN_IMAGE_GATE = """/no_think
You are checking ONE multiple-choice item against the street-view photo it was written for. You can only pass or reject it; you cannot fix it.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"pass":true,"reason":"..."}}

Item type: {item_type}
Question: {question}
Options:
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
Keyed answer: {answer}

Set pass to true only if ALL hold, judged directly from the photo:
- The keyed option is true and decidable from this photo alone.
- Every other option is false for this photo; there is no second defensible answer.
- If item type is "false_premise": the feature the question presupposes is genuinely NOT present, and the keyed option is the one stating so.
- If item type is "cannot_determine": the asked property is genuinely not assessable from this photo, and the keyed option is the abstention.
- The item does not depend on an exact size, width, or distance, and is not a subjective quality rating.
"""

# G2 — blind answerer (no image). Also reused (with image) for G4/G6.
BLIND_ANSWER_PROMPT = """/no_think
Answer the question. Reply with only one letter: A, B, C, or D.

Question: {question}
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
"""

# G3 — options-only answerer (no image, no question)
OPTIONS_ONLY_PROMPT = """/no_think
You are guessing the most plausible answer for a street-view multiple-choice item.
You do not see the photo or the question. Use only the answer options.
Reply with only one letter: A, B, C, or D.

A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
"""

# G5a — caption (small VLM, image attached)
CAPTION_PROMPT = """/no_think
Describe this street-view photo in ONE plain sentence: scene type and the main visible elements. Do not mention accessibility, barriers, or user groups.

Return only the final JSON object. Do not write analysis, markdown, explanation, or prose.
Use this schema:
{{"caption":"..."}}
"""

# G5b — caption answerer (text model, no image)
CAPTION_ANSWER_PROMPT = """/no_think
Answer the question using only this one-sentence description of the photo.
Reply with only one letter: A, B, C, or D.

Description: {caption}

Question: {question}
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
"""
