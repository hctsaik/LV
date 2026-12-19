## ADDED Requirements

### Requirement: Review source images and annotation geometry
LV SHALL check every inventoried detection image, including negatives, for duplicate boxes and compare supplied, confidence-bearing predictions with annotations to flag potential omissions, shifts and size differences.

#### Scenario: Negative image and ambiguous overlap
- **WHEN** a negative image has a high-confidence prediction and another image has an overlapping prediction
- **THEN** only the unmatched prediction without substantial overlap is reported as a possible omission and both sources can be inspected

### Requirement: Review repeated images and leakage
LV SHALL identify exact and visually similar images, distinguish cross-split pairs and show both sources.

#### Scenario: Same content in two splits
- **WHEN** a training image is duplicated in validation
- **THEN** a single cross-split pair is reported even if the image contains multiple objects

### Requirement: Use Annotation on copies
LV SHALL send the selected original image and boxes to Annotation and validate returned geometry before offering a corrected annotation copy.

#### Scenario: Return from editing
- **WHEN** a rectangle is modified in Annotation
- **THEN** LV displays the returned boxes for that source only and leaves the original files unchanged

### Requirement: Evaluate and rescore
LV SHALL report final and pending decisions separately, compare available rankings against reviewed labels, and support explicit three-fold rescoring with corrected training labels.

#### Scenario: Review-dependent training
- **WHEN** a reviewer requests rescoring
- **THEN** excluded examples do not train, held-out groups remain isolated and prior decisions are retained
