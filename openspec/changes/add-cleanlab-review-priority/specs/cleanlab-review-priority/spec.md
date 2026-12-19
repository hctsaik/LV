## ADDED Requirements

### Requirement: Optional model consensus
CleanLab SHALL retain the complete kNN ranking by default and provide an optional priority queue with strict model majority, including the active model, for the same proposed class.

#### Scenario: Disagreement and abstention
- **WHEN** a second model disagrees or has no mismatch in a two-model run
- **THEN** the record is absent from consensus and still accessible in the complete list

#### Scenario: Single model
- **WHEN** only one model was analyzed
- **THEN** the UI explains how to enable consensus and independent per-class thresholds remain available

### Requirement: Per-class thresholds and interpretable decisions
CleanLab SHALL calculate thresholds from original class support and cohesion per participating model, display before and after counts and individual votes, and retain review decisions across rankings.

#### Scenario: Review a priority record
- **WHEN** a reviewer saves a priority decision and switches to the complete list
- **THEN** the saved decision is shown on the same image or object without an automatic label change

#### Scenario: Changed model set
- **WHEN** the model set changes after the priority ranking was displayed
- **THEN** the old ranking identifier cannot be reused for the new set
