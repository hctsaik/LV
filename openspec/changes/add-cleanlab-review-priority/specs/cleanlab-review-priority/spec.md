## ADDED Requirements

### Requirement: Optional model consensus
CleanLab SHALL retain every active-model kNN candidate exactly once in every ordering. In consensus mode, priority SHALL require a strict model majority, including the active model, for the same proposed class.

#### Scenario: Disagreement and abstention
- **WHEN** a second model disagrees or has no mismatch in a two-model run
- **THEN** the record follows the priority rows in the same list, retaining the primary suggestion, evidence and review controls

#### Scenario: Single model
- **WHEN** only one model was analyzed
- **THEN** the UI explains how to enable consensus and independent per-class thresholds remain available

### Requirement: Per-class thresholds and interpretable decisions
CleanLab SHALL calculate thresholds from original class support and cohesion per participating model, display total and priority counts and individual votes, and retain review decisions across rankings.

#### Scenario: Review a priority record
- **WHEN** a reviewer saves a priority decision and switches to the complete list
- **THEN** the saved decision is shown on the same image or object without an automatic label change

#### Scenario: Changed model set
- **WHEN** the model set changes after the priority ranking was displayed
- **THEN** the old ranking identifier cannot be reused for the new set

#### Scenario: Retain original order after the priority rows
- **WHEN** either or both ranking options are enabled
- **THEN** the prior priority rows keep their order and all other candidates follow in their original relative order with continuous ranks, including across page boundaries

#### Scenario: No majority
- **WHEN** no candidates meet the priority rules
- **THEN** the complete original candidate order and progress remain available

#### Scenario: Review on the second page
- **WHEN** the first 30 records are prioritized and more records exist
- **THEN** the reviewer can advance directly to record 31, inspect it and save a decision that remains visible in the original order

#### Scenario: Rounded bounding box
- **WHEN** a valid six-decimal YOLO rectangle extends beyond an edge only by rounding of the center and half-size
- **THEN** the review can be saved without changing coordinates and larger overruns remain blocked
