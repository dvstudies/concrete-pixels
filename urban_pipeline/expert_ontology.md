# Ontology Summary for Elements and Components Used for Prompting the LMMs Models

## Accessibility Question Generation Policy

The dataset should test whether a vision-language model can autonomously detect visual evidence that matters for accessibility analysis. A useful question is not a generic recognition question. It should ask about a visible barrier, affordance, or usability condition tied to a main domain's key metrics and core rationale.

High-value question targets:
- Pathway Infrastructure: clear width, continuity, surface condition, slope, curb ramps, tactile cues, crossings, obstructions, abrupt level changes.
- Vehicular Infrastructure: vehicle occupancy or parking that narrows movement space, segregation from pedestrians, curbside gaps, rail/roadway height changes, unsafe encroachment.
- Building Interface: step-free access, ramps, thresholds, gates, entrance clearances, door reachability, recessed or raised entries.
- Safety & Signage: visibility and placement of signs, markings, lights, bollards, guard rails, warnings, and physical protection.
- Public Amenities: whether seating, bins, shelters, fountains, or rest areas are reachable, usable, clean, and placed without obstructing circulation.
- Natural / Green Infrastructure: shade, clearance, root/vegetation obstruction, drainage, water hazards, barriers, and slope-related access issues.
- Dynamic Actors: crowding, encroachment, mobility aid use, pedestrian-vehicle conflicts, temporary blockage, and movement safety.

Reject weak question targets:
- Pure color, material, object category, architectural style, or vehicle model questions.
- Counting objects unless the count directly indicates occupancy, blockage, crowding, or usable capacity.
- Questions that can be answered as visual trivia without assessing accessibility, safety, usability, comfort, or inclusive access.
- Images where no clear accessibility-relevant barrier or affordance is visible should produce no cue.

| Main Domain | Elements (Grouped) | Key Metrics | Core Rationale | References |
|---|---|---|---|---|
| Pathway Infrastructure | Pedestrian Paths & Crossings | Width, slope, condition, tactile/ramps/signals | Ensure continuous, safe, accessible paths | New Urbanism, Jan Gehl, ADA, Complete Streets |
| Vehicular Infrastructure | Roadways, Lanes, Parking, Rail | Width, condition, occupancy, segregation, height, gaps | Accommodate diverse transport, ensure safety | Transit-oriented development, Complete Streets, ADA |
| Public Amenities | Seating, Shelters, Fountains, Toilets, Waste, Rest Areas | Dimensions, space, features, condition, cleanliness | Provide accessible, hygienic, comfortable facilities | Jan Gehl, Universal Design, ADA |
| Safety & Signage | Traffic/Street Lights, Bollards, Audio Signals, Guard Rails | Height, illumination, visibility, spacing, volume, clarity | Provide clear signals, lighting, physical protection | CPTED, ADA, Kevin Lynch |
| Natural Environment | Trees, Green Spaces, Water Bodies, Vegetation | Clearance, canopy, health, width, maintenance, barriers | Integrate nature safely, provide shade, manage water | Biophilic Design, Urban Ecology, Heat Island Mitigation |
| Dynamic Actors | Pedestrians (incl. mobility aid users), Vehicles | Density, mobility aid use, speed, obstruction, encroachment | Understand user behavior, ensure safe movement | Jane Jacobs, Jan Gehl |
| Mobility Support | Boarding Platforms, Charging Stations, Kiosks | Height, gap, cable length, clear space, screen/interface | Facilitate accessible transit, charging, info access | ADA, Universal Design |
| Building Interface | Entrances, Frontages, Facades | Step-free access, door width, transparency, density, condition | Ensure accessible entry, promote vibrant street life | Jane Jacobs, New Urbanism, Human-scale design |
| Land Use Indicators | Storefronts, Land Use Type | Retail frontage, vacancy, dominant use, mixed-use score | Assess commercial vitality, functional diversity | Jane Jacobs, New Urbanism |
| Social Infrastructure | Public Art, Playgrounds | Tactile elements, multilingual, sensory play, transfers | Promote cultural engagement, inclusive recreation | Biophilic Design, William H. Whyte |
| Technology | Smart City Sensors | Sensor type, visibility, placement height | Monitor environment, ensure sensor accessibility | Smart City Infrastructure |
| Temporary Conditions | Event Infrastructure | Duration, accessibility provisions, crowd density | Manage temporary impacts on accessibility | Temporal Urbanism |
| Environmental Hazards | Air Quality, Flood Risk | Visibility, haze, drainage capacity, flood barriers | Assess and mitigate environmental risks | Environmental Adaptation, Green Infrastructure |
| Sensory Environment | Visual Complexity, Acoustic Comfort | Façade variation, color entropy, quiet zones, natural sounds | Enhance sensory experience and comfort | Kevin Lynch, Jan Gehl |
| Community Spaces | Gardens, Plazas | Accessibility paths, raised beds, seating density, shade | Foster community interaction, accessible recreation | William H. Whyte, Jan Gehl |
| Universal Design | Signage, Alerts, Beach Access, Play Equipment | Height, braille, contrast, visual/tactile alerts, firm paths, adaptive equipment | Ensure universal usability and safety | ADA, Universal Design Principles |
| Health Infrastructure | Emergency Access, Healthcare Facilities, Wellness | Visibility, access time, adaptability, clarity, height, multilingual | Support public health, accessible healthcare | CPTED, Universal Design, Public Health Urbanism |
| Green Infrastructure | Sustainable Drainage, Green Spaces, Water Conservation | Slope, vegetation, absorption, height, width, yield | Promote sustainability, ecological benefits, green spaces | Biophilic Design, Green Infrastructure |
| Safety Infrastructure | Structural Safety, Emergency Access, Warning Systems, Security | Gap, clearance, visibility, ramp access, illumination, audibility | Protect from hazards, ensure emergency accessibility | Safety Engineering, CPTED, Disaster Preparedness |
| Cultural Infrastructure | Heritage/Library/Theater Access, Sensory Trails, Public Art | Ramp integration, tactile models, audio description, automatic doors, viewing angles, braille | Ensure inclusive access to cultural experiences | Cultural Inclusion, Universal Design |
| Economic Infrastructure | Financial Access, Retail, Workspaces | Reach height, audio guidance, contactless, counter height, adjustable desks | Promote financial and economic accessibility | Economic Inclusion, Universal Design |
| Education Infrastructure | School/Campus Crossings/Paths, Learning Spaces, Wayfinding | Signal timing, curb extensions, braille panels, seating, shade, slope, trail width | Create inclusive and safe learning environments | Safe Routes to School, Universal Design in Education |
| Housing Accessibility | Entry, Interior Design, Overall Design | Threshold height, landing depth, reinforcement, clearance, adjustable counters, visual clarity | Design accessible and adaptable residential spaces | Visitability Standards, Universal Design, Aging-in-Place |
| Digital Inclusion | Internet Access, Device Access, Navigation, Immersive Experiences | Signal strength, screen height, software, app compatibility, port types | Ensure equitable access to digital technologies | Digital Inclusion Frameworks, Smart City Connectivity |
| Animal Accommodation | Service Animal Support, Wildlife Habitats, Pet Hygiene | Surface material, drainage, width, height, fountain height, viewing safety, bag supply | Provide facilities for animals in urban spaces | Service Animal Accessibility, Urban Biodiversity |
| Seasonal Adaptation | Winter Safety, Heat Protection, Maintenance, Environmental Alerts | Coverage, activation temperature, UV blocking, removal frequency, glare control | Adapt urban spaces for year-round usability | Seasonal Adaptation Strategies, Winter Urbanism |
| Transportation Infrastructure | Water Transit, Multimodal Hubs, Shared Mobility, Specialized Transit | Slope, gaps, wayfinding, transfer distances, seating density, adaptive bike %, level boarding | Ensure accessible and integrated public transport | Transit-Oriented Development, Complete Streets |
